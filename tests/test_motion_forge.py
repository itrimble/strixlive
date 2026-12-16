# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for LTX-Video Motion Forge and AvatarForcing clip/persona controls."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from halolive.engine.interface import FRAME_BYTES, SAMPLES_PER_FRAME, unpack_sal1
from halolive.video.avatarforcing_worker import AvatarForcingWorker, BLOCK_FRAMES
from halolive.video.motion_forge import (
    MOTION_SIZE,
    MotionForgeEngine,
    bookend_frames_to_home,
    boomerang_return_to_home,
    forward_settle_to_home,
    match_portrait_tone,
    motion_forge_available,
    read_mp4_rgb24,
    write_mp4_rgb24,
)


def test_match_portrait_tone_and_bookend_to_home():
    rng = np.random.default_rng(7)
    ref = np.clip(rng.normal(128.0, 28.0, size=(MOTION_SIZE, MOTION_SIZE, 3)), 0, 255).astype(np.uint8)
    raw = np.clip(ref.astype(np.float32) * 0.65 + 55.0, 0, 255).astype(np.uint8)
    frames = np.repeat(raw[None, :, :, :], 16, axis=0)
    frames[4:10, 120:200, 120:200] = 220

    matched = match_portrait_tone(frames, ref)
    assert matched.shape == frames.shape
    assert matched.dtype == np.uint8

    bookended = bookend_frames_to_home(matched, ref, head_blend_frames=2, tail_blend_frames=5)
    assert np.array_equal(bookended[0], ref)
    assert np.array_equal(bookended[-1], ref)
    assert not np.array_equal(bookended[6], ref)


def test_mp4_rgb24_roundtrip_dimensions_and_count(tmp_path):
    pytest.importorskip("av")
    n_frames = 12
    frames = np.zeros((n_frames, MOTION_SIZE, MOTION_SIZE, 3), dtype=np.uint8)
    for idx in range(n_frames):
        frames[idx, :, :, 0] = (idx * 18) % 255
        frames[idx, :, :, 1] = 90
        frames[idx, :, :, 2] = 180

    mp4_path = tmp_path / "warm_smile.mp4"
    write_mp4_rgb24(frames, mp4_path, fps=25)
    assert mp4_path.is_file() and mp4_path.stat().st_size > 1024

    decoded = read_mp4_rgb24(mp4_path, size=MOTION_SIZE)
    assert len(decoded) == n_frames
    assert all(len(frame) == FRAME_BYTES for frame in decoded)


def test_motion_forge_catalog_prompts_and_availability(tmp_path, monkeypatch):
    model_dir = tmp_path / "ltx-video"
    clips_dir = tmp_path / "clips"
    assets_dir = tmp_path / "sparklive"
    monkeypatch.setenv("HALOLIVE_MOTION_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("HALOLIVE_MOTION_CLIPS_DIR", str(clips_dir))
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(assets_dir))
    monkeypatch.delenv("HALOLIVE_MOTION_FORGE", raising=False)

    assert motion_forge_available() is False
    model_dir.mkdir(parents=True)
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    assert motion_forge_available() is True

    monkeypatch.setenv("HALOLIVE_MOTION_FORGE", "0")
    assert motion_forge_available() is False
    monkeypatch.setenv("HALOLIVE_MOTION_FORGE", "1")

    forge = MotionForgeEngine()
    prompts = forge.list_prompts()
    assert prompts["ok"] is True
    assert "warm_smile" in prompts["prompts"]
    encoded = forge.encode_prompt("Confident slight nod and warm chuckle")
    assert encoded["ok"] is True
    assert encoded["name"] in forge.list_prompts()["prompts"]

    std_clip = clips_dir / "velvet" / "warm_smile.mp4"
    std_clip.parent.mkdir(parents=True)
    std_clip.write_bytes(b"\x00" * 2048)

    dyn_clip = assets_dir / "avatars" / "velvet-avatar" / "clips" / "forged_salute.mp4"
    dyn_clip.parent.mkdir(parents=True)
    dyn_clip.write_bytes(b"\x00" * 2048)

    listing = forge.list_clips("velvet")
    assert [c["id"] for c in listing["standard"]] == ["warm_smile"]
    assert [c["id"] for c in listing["dynamic"]["clips"]] == ["forged_salute"]
    assert forge.find_clip_mp4("velvet", "warm_smile") == std_clip
    assert forge.find_clip_mp4("velvet", "salute") is None
    assert forge.find_clip_mp4("velvet", "forged_salute") == dyn_clip


class _StubRunner:
    block_frames = BLOCK_FRAMES

    def __init__(self) -> None:
        self.refs: list[str] = []
        self.primed = 0

    def set_reference(self, image_path: str) -> None:
        self.refs.append(image_path)

    def prime(self, *, decode: bool = False) -> None:
        self.primed += 1

    def encode_audio_16k(self, pcm_16k: np.ndarray) -> np.ndarray:
        n_frames = max(BLOCK_FRAMES, int(len(pcm_16k) // 640))
        rem = n_frames % BLOCK_FRAMES
        if rem:
            n_frames += BLOCK_FRAMES - rem
        return np.zeros((1, n_frames, 8), dtype=np.float32)

    def silence_slice(self, phase: int, length: int) -> tuple[np.ndarray, int]:
        return np.zeros((1, length, 8), dtype=np.float32), (phase + length) % 50

    def step_block(self, wa_blk: np.ndarray, *, block_idx: int = 0, sync_timing: bool = False):
        fill = 30 if len(self.refs) <= 1 else 90
        rgb = np.full((BLOCK_FRAMES, MOTION_SIZE, MOTION_SIZE, 3), fill, dtype=np.uint8)
        return rgb, SimpleNamespace(total_s=0.01, fps=25.0, decode_s=0.005, flow_s=0.005)


def test_worker_motion_clip_playback_speech_preemption_and_reload_reference():
    stub = _StubRunner()
    worker = AvatarForcingWorker(lambda: stub, idle_mode="loop", idle_blocks=1)
    try:
        worker.wait_ready(timeout=5.0)
        clip_frame = bytes([11, 22, 33]) * (MOTION_SIZE * MOTION_SIZE)
        queued = worker.enqueue_motion_clip([clip_frame] * 12, "warm_smile", smooth_bridge=0)
        assert queued == 20
        assert worker.active_clip == "warm_smile"

        chunk1 = worker.next_chunk()
        assert chunk1.note == "motion:warm_smile"
        assert chunk1.speech is False
        flags, rgb, _pcm = unpack_sal1(chunk1.sal1)
        assert flags == 0
        assert rgb[:3] == b"\x0b\x16\x21"

        # Drain one idle chunk so _last_emitted_frame is 30, then test smooth_bridge=5 blends 30 -> 11.
        _drain = worker.next_chunk()
        _idle = worker.next_chunk()
        bridged_q = worker.enqueue_motion_clip([clip_frame] * 12, "smooth_smile", smooth_bridge=5)
        assert bridged_q == 30
        bchunk = worker.next_chunk()
        _, brgb, _ = unpack_sal1(bchunk.sal1)
        assert 11 < brgb[0] < 30

        # Enqueue speech and let it render before popping next_chunk -> preempts _motion_out
        n_pcm44 = SAMPLES_PER_FRAME * BLOCK_FRAMES
        pcm44 = (b"\x01\x00" * n_pcm44)
        pcm16 = np.zeros(640 * BLOCK_FRAMES, dtype=np.float32)
        worker.enqueue_speech(pcm44, pcm16)
        deadline = time.monotonic() + 2.0
        while worker.queued_speech_chunks() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)

        speech_chunk = worker.next_chunk()
        assert speech_chunk.speech is True
        assert worker.active_clip is None

        worker.reload_reference("/tmp/velvet.png")
        deadline = time.monotonic() + 2.0
        while "/tmp/velvet.png" not in stub.refs and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "/tmp/velvet.png" in stub.refs
        assert stub.primed >= 1
    finally:
        worker.shutdown()


def test_boomerang_return_to_home_avoids_ghosting_and_lands_exact():
    ref = np.full((64, 64, 3), 20, dtype=np.uint8)
    fwd = np.zeros((25, 64, 64, 3), dtype=np.uint8)
    for i in range(25):
        fwd[i, :, :, :] = 20 + i * 6
    out = boomerang_return_to_home(fwd, ref, target_frames=57, head_blend_frames=2)
    assert out.shape == (57, 64, 64, 3)
    assert np.array_equal(out[0], ref)
    assert np.array_equal(out[-1], ref)
    assert int(out[24].mean()) >= 150
    # Smooth cosine return reaches near home well before final landing frames.
    assert abs(float(out[46].mean()) - float(ref.mean())) < 35.0


def test_forward_settle_to_home_preserves_forward_order():
    ref = np.full((32, 32, 3), 10, dtype=np.uint8)
    fwd = np.zeros((24, 32, 32, 3), dtype=np.uint8)
    for i in range(24):
        fwd[i, :, :, :] = 10 + i * 5
    out = forward_settle_to_home(fwd, ref, head_blend_frames=4, tail_blend_frames=8)
    assert out.shape == fwd.shape
    assert np.array_equal(out[0], ref)
    assert np.array_equal(out[-1], ref)
    assert int(out[12].mean()) == 70


def test_worker_auto_idle_clip_injection_and_speech_preemption():
    stub = _StubRunner()
    clip_frame = bytes([44, 55, 66]) * (MOTION_SIZE * MOTION_SIZE)
    calls = 0

    def _provide():
        nonlocal calls
        calls += 1
        return "idle-curious", [clip_frame] * 10

    worker = AvatarForcingWorker(
        lambda: stub,
        idle_mode="loop",
        idle_blocks=1,
        idle_clip_provider=_provide,
        idle_clip_interval_s=0.05,
    )
    try:
        worker.wait_ready(timeout=5.0)
        time.sleep(0.08)
        for _ in range(15):
            ch = worker.next_chunk()
            if ch.note == "motion:idle-curious":
                break
            time.sleep(0.02)
        assert calls >= 1
        assert ch.note == "motion:idle-curious"
    finally:
        worker.shutdown()
