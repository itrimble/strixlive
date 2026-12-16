# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for AvatarForcing spec, pink noise, and worker SAL1 loop."""

from __future__ import annotations

import time
import numpy as np

from halolive.engine.interface import (
    FRAME_BYTES,
    SAMPLES_PER_FRAME,
    EngineError,
    require_unverified,
    unpack_sal1,
)
from halolive.video.avatarforcing import AVATARFORCING_SPEC, shaped_pink_noise
from halolive.video.avatarforcing_worker import AvatarForcingWorker


class _FakeRunner:
    block_frames = 10

    def __init__(self) -> None:
        self.calls = 0

    def encode_audio_16k(self, pcm_16k: np.ndarray) -> np.ndarray:
        n_frames = max(1, int(np.ceil(len(pcm_16k) / 640)))
        return np.zeros((1, n_frames, 512), dtype=np.float32)

    def silence_slice(self, phase: int, length: int) -> tuple[np.ndarray, int]:
        return np.zeros((1, length, 512), dtype=np.float32), (phase + length) % 125

    def step_block(
        self, avatar_wa_10: np.ndarray, *, block_idx: int = 0, sync_timing: bool = False
    ) -> tuple[np.ndarray, dict]:
        self.calls += 1
        val = (block_idx % 200) + 10
        rgb = np.full((10, 512, 512, 3), val, dtype=np.uint8)
        return rgb, {"total_s": 0.01, "fps": 1000.0}


def test_avatarforcing_spec_stays_honest():
    assert AVATARFORCING_SPEC["amd_verified"] is False
    assert AVATARFORCING_SPEC["measured_on_amd"] is False
    assert AVATARFORCING_SPEC["block_frames"] == 10
    assert AVATARFORCING_SPEC["fps"] == 25
    assert AVATARFORCING_SPEC["license"] == "CC BY-NC 4.0"


def test_shaped_pink_noise_level_and_determinism():
    a = shaped_pink_noise(16000, sample_rate=16000, level_dbfs=-50.0, seed=42)
    b = shaped_pink_noise(16000, sample_rate=16000, level_dbfs=-50.0, seed=42)
    assert a.dtype == np.float32
    assert a.shape == (16000,)
    assert np.allclose(a, b)
    rms = float(np.sqrt(np.mean(a * a)))
    expected = 10.0 ** (-50.0 / 20.0)
    assert abs(rms - expected) < 1e-4


def test_worker_emits_10_frame_sal1_idle_speech_and_barge_in():
    worker = AvatarForcingWorker(_FakeRunner)
    try:
        worker.wait_ready(timeout=5.0)
        idle = worker.next_chunk(timeout=5.0)
        assert idle.speech is False
        assert idle.lip_sync is True
        assert idle.amd_verified is False
        assert idle.n_frames == 10
        flags, rgb, pcm = unpack_sal1(idle.sal1)
        assert flags == 0
        assert len(rgb) == FRAME_BYTES * 10
        assert len(pcm) == SAMPLES_PER_FRAME * 2 * 10

        # Enqueue 0.8s (2 blocks) of speech
        pcm44 = b"\x01\x00" * (SAMPLES_PER_FRAME * 20)
        pcm16 = np.zeros(12800, dtype=np.float32)
        frames = worker.enqueue_speech(pcm44, pcm16)
        assert frames == 20

        # Wait briefly for worker to encode & push speech chunks
        deadline = time.monotonic() + 5.0
        while worker.queued_speech_chunks() < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert worker.queued_speech_chunks() >= 1

        speech_chunk = worker.next_chunk(timeout=5.0)
        assert speech_chunk.speech is True
        assert speech_chunk.lip_sync is True
        s_flags, s_rgb, s_pcm = unpack_sal1(speech_chunk.sal1)
        assert s_flags == 1
        assert len(s_rgb) == FRAME_BYTES * 10
        assert len(s_pcm) == SAMPLES_PER_FRAME * 2 * 10

        # Barge-in drops remaining speech chunk(s)
        dropped = worker.barge_in()
        assert dropped >= 1
        after = worker.next_chunk(timeout=5.0)
        assert after.speech is False
    finally:
        worker.shutdown()


def test_require_unverified_allows_lip_sync_only_for_avatarforcing():
    require_unverified(
        {
            "amd_verified": False,
            "video_backend": "avatarforcing",
            "capabilities": {"lip_sync": True},
        }
    )
    try:
        require_unverified(
            {
                "amd_verified": False,
                "video_backend": "none",
                "capabilities": {"lip_sync": True},
            }
        )
        raise AssertionError("non-avatarforcing lip_sync should be refused")
    except EngineError:
        pass


def test_worker_next_chunk_waits_for_pending_speech_instead_of_idle():
    class _SlowRunner(_FakeRunner):
        def step_block(
            self, avatar_wa_10: np.ndarray, *, block_idx: int = 0, sync_timing: bool = False
        ) -> tuple[np.ndarray, dict]:
            time.sleep(0.06)
            return super().step_block(avatar_wa_10, block_idx=block_idx, sync_timing=sync_timing)

    worker = AvatarForcingWorker(_SlowRunner, idle_blocks=2)
    try:
        worker.wait_ready(timeout=5.0)
        # Prime cached _last_idle_chunk first.
        idle = worker.next_chunk(timeout=5.0)
        assert idle.speech is False

        pcm44 = b"\x01\x00" * (SAMPLES_PER_FRAME * 10)
        pcm16 = np.zeros(6400, dtype=np.float32)
        worker.enqueue_speech(pcm44, pcm16)

        # Even while step_block takes 60 ms, next_chunk waits briefly for speech
        # instead of emitting a stale cached idle chunk.
        got = worker.next_chunk(timeout=5.0)
        assert got.speech is True
    finally:
        worker.shutdown()


def test_worker_prioritize_tts_pauses_idle_renders():
    worker = AvatarForcingWorker(_FakeRunner)
    try:
        worker.wait_ready(timeout=5.0)
        assert worker._tts_active == 0
        with worker.prioritize_tts():
            assert worker._tts_active == 1
        assert worker._tts_active == 0

        try:
            with worker.prioritize_tts():
                assert worker._tts_active == 1
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert worker._tts_active == 0
    finally:
        worker.shutdown()


def test_worker_loop_idle_mode_uses_zero_gpu_after_init():
    runners: list[_FakeRunner] = []

    def _make() -> _FakeRunner:
        r = _FakeRunner()
        runners.append(r)
        return r

    worker = AvatarForcingWorker(_make, idle_mode="loop", idle_blocks=2)
    try:
        worker.wait_ready(timeout=5.0)
        assert runners[0].calls == 2
        seen_first_bytes = []
        for _ in range(6):
            chunk = worker.next_chunk(timeout=5.0)
            assert chunk.speech is False
            flags, rgb, _pcm = unpack_sal1(chunk.sal1)
            assert flags == 0
            seen_first_bytes.append(rgb[0])
        assert runners[0].calls == 2
        # Ping-pong over 2 blocks (block 0=val 10, block 1=val 11 -> 10, 11, 11, 10, 10, 11)
        assert seen_first_bytes == [10, 11, 11, 10, 10, 11]
    finally:
        worker.shutdown()


def test_worker_loop_emits_cpu_settle_chunk_after_speech_without_extra_gpu_step():
    runners: list[_FakeRunner] = []

    def _make() -> _FakeRunner:
        r = _FakeRunner()
        runners.append(r)
        return r

    worker = AvatarForcingWorker(_make, idle_mode="loop", idle_blocks=2)
    try:
        worker.wait_ready(timeout=5.0)
        assert runners[0].calls == 2

        # Enqueue 1 speech block (block_idx=2 -> val 12)
        pcm44 = b"\x01\x00" * (SAMPLES_PER_FRAME * 10)
        pcm16 = np.zeros(6400, dtype=np.float32)
        worker.enqueue_speech(pcm44, pcm16)

        speech = worker.next_chunk(timeout=5.0)
        assert speech.speech is True
        assert runners[0].calls == 3

        # Wait briefly until worker finishes post-speech settle chunk creation
        deadline = time.monotonic() + 2.0
        while worker._settle_chunk is None and time.monotonic() < deadline:
            time.sleep(0.005)

        settle = worker.next_chunk(timeout=5.0)
        assert settle.speech is False
        assert "settle" in settle.note.lower()
        assert runners[0].calls == 3  # 0 extra GPU step_block calls!

        flags, rgb, _pcm = unpack_sal1(settle.sal1)
        assert flags == 0
        # Smoothstep monotonic transition from speech val 12 toward idle block 0 val 10
        assert rgb[0] == 12
        assert rgb[-FRAME_BYTES] == 10

        idle_next = worker.next_chunk(timeout=5.0)
        assert idle_next.speech is False
        assert runners[0].calls == 3
    finally:
        worker.shutdown()


def test_require_unverified_accepts_flashhead_lite_and_rejects_none() -> None:
    import pytest

    from halolive.engine.interface import EngineError, require_unverified

    require_unverified(
        {
            "amd_verified": False,
            "video_backend": "flashhead_lite",
            "capabilities": {"lip_sync": True},
        }
    )
    with pytest.raises(EngineError):
        require_unverified(
            {
                "amd_verified": False,
                "video_backend": "none",
                "capabilities": {"lip_sync": True},
            }
        )


def test_flashhead_lite_worker_emits_24_frame_sal1_idle_speech_settle_and_barge_in() -> None:
    import time

    import numpy as np

    from halolive.engine.interface import FRAME_BYTES, SAMPLES_PER_FRAME, unpack_sal1
    from halolive.video.flashhead_worker import FH_BLOCK_FRAMES, FlashHeadLiteWorker

    class _FakeFlashHeadRunner:
        block_frames = FH_BLOCK_FRAMES

        def __init__(self) -> None:
            self.idle_calls = 0
            self.speech_calls = 0
            self.reset_calls = 0

        def step_idle(self):
            self.idle_calls += 1
            return np.full((FH_BLOCK_FRAMES, 512, 512, 3), 24, dtype=np.uint8), {
                "backend": "flashhead_lite",
                "fps": 31.6,
                "total_s": 0.76,
            }

        def step_pcm16(self, pcm16: np.ndarray, *, sync_timing: bool = False):
            self.speech_calls += 1
            if len(pcm16) > 0:
                time.sleep(0.01)
            return np.full((FH_BLOCK_FRAMES, 512, 512, 3), 180, dtype=np.uint8), {
                "backend": "flashhead_lite",
                "fps": 31.6,
                "total_s": 0.76,
            }

        def reset_state(self) -> None:
            self.reset_calls += 1

    fake = _FakeFlashHeadRunner()
    worker = FlashHeadLiteWorker(lambda: fake, idle_blocks=2)
    try:
        worker.wait_ready(timeout=2.0)
        assert fake.idle_calls == 2
        assert fake.reset_calls == 1

        for _ in range(3):
            idle_chunk = worker.next_chunk()
            assert idle_chunk.speech is False
            assert idle_chunk.lip_sync is True
            assert idle_chunk.n_frames == FH_BLOCK_FRAMES
            flags, rgb, pcm = unpack_sal1(idle_chunk.sal1)
            assert flags == 0
            assert len(rgb) == FH_BLOCK_FRAMES * FRAME_BYTES
            assert len(pcm) == FH_BLOCK_FRAMES * SAMPLES_PER_FRAME * 2
        assert fake.idle_calls == 2

        frames = worker.enqueue_speech(
            b"\x01\x02" * (FH_BLOCK_FRAMES * SAMPLES_PER_FRAME),
            np.zeros(FH_BLOCK_FRAMES * 640, dtype=np.float32),
        )
        assert frames == FH_BLOCK_FRAMES

        speech_chunk = worker.next_chunk()
        assert speech_chunk.speech is True
        assert speech_chunk.lip_sync is True
        assert speech_chunk.n_frames == FH_BLOCK_FRAMES
        flags, rgb, _ = unpack_sal1(speech_chunk.sal1)
        assert flags == 1
        assert len(rgb) == FH_BLOCK_FRAMES * FRAME_BYTES
        assert fake.speech_calls == 1

        settle_chunk = worker.next_chunk()
        assert settle_chunk.speech is False
        assert settle_chunk.note == "FlashHead-Lite idle settle"
        assert settle_chunk.n_frames == FH_BLOCK_FRAMES
        assert fake.idle_calls == 2

        worker.enqueue_speech(
            b"\x03\x04" * (3 * FH_BLOCK_FRAMES * SAMPLES_PER_FRAME),
            np.zeros(3 * FH_BLOCK_FRAMES * 640, dtype=np.float32),
        )
        dropped = worker.barge_in()
        assert dropped >= 1
        assert worker.queued_speech_chunks() == 0
        post = worker.next_chunk()
        assert post.speech is False
    finally:
        worker.shutdown()


def test_flashhead_sharpen_frames_preserves_shape_and_bounds() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    from halolive.video.flashhead_worker import _sharpen_frames_torch

    img = torch.zeros((2, 8, 8, 3), dtype=torch.float32)
    img[:, :, 4:, :] = 200.0
    assert torch.equal(_sharpen_frames_torch(img, 0.0), img)
    out = _sharpen_frames_torch(img, 0.2)
    assert out.shape == img.shape
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 255.0
    assert float(out[0, 3, 4, 0]) > 200.0


def test_worker_prioritize_tts_yields_speech_when_buffered() -> None:
    import time

    import numpy as np

    from halolive.engine.interface import SAMPLES_PER_FRAME
    from halolive.video.avatarforcing_worker import AvatarForcingWorker

    class _CountingSpeechRunner:
        block_frames = 10

        def __init__(self) -> None:
            self.calls = 0

        def encode_audio_16k(self, pcm_16k: np.ndarray):
            return np.zeros((1, max(10, len(pcm_16k) // 640), 1), dtype=np.float32)

        def silence_slice(self, phase: int, length: int):
            return np.zeros((1, length, 1), dtype=np.float32), phase + length

        def step_block(self, avatar_wa_10, *, block_idx: int = 0, sync_timing: bool = False):
            self.calls += 1
            time.sleep(0.01)
            return np.full((10, 512, 512, 3), 20, dtype=np.uint8), type(
                "_S", (), {"total_s": 0.01, "fps": 100.0, "decode_s": 0.005, "flow_s": 0.005}
            )()

    runner = _CountingSpeechRunner()
    worker = AvatarForcingWorker(lambda: runner, idle_mode="loop", idle_blocks=1)
    try:
        worker.wait_ready(timeout=2.0)
        calls_after_idle = runner.calls

        with worker.prioritize_tts():
            # Enqueue 4 speech blocks while TTS is prioritized.
            worker.enqueue_speech(
                b"\x01\x02" * (4 * 10 * SAMPLES_PER_FRAME),
                np.zeros(4 * 10 * 640, dtype=np.float32),
            )
            deadline = time.monotonic() + 1.0
            while worker.queued_speech_chunks() < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.06)
            assert worker.queued_speech_chunks() == 2
            assert runner.calls == calls_after_idle + 2

        deadline2 = time.monotonic() + 1.0
        while worker.queued_speech_chunks() < 4 and time.monotonic() < deadline2:
            time.sleep(0.01)
        assert worker.queued_speech_chunks() == 4
    finally:
        worker.shutdown()
