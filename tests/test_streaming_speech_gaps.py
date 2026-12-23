# SPDX-License-Identifier: Apache-2.0
"""Streamed TTS pieces must play as one continuous utterance (no mid-reply padding or idle filler)."""

from __future__ import annotations

import threading
import time

import numpy as np

from halolive.engine.interface import unpack_sal1
from halolive.video.avatarforcing_worker import AvatarForcingWorker
from tests.test_avatarforcing import _FakeRunner

BLOCK_44K = 17640  # samples in one 400 ms block


def _piece(seconds: float, value: int) -> tuple[bytes, np.ndarray]:
    n44 = int(round(seconds * 44100))
    return (
        np.full(n44, value, dtype="<i2").tobytes(),
        np.full(int(round(seconds * 16000)), 0.1, dtype=np.float32),
    )


def _drain_speech(worker: AvatarForcingWorker, blocks: int) -> np.ndarray:
    out = []
    for _ in range(blocks):
        chunk = worker.next_chunk(timeout=5.0)
        assert chunk.speech is True, "idle filler was played in the middle of a reply"
        out.append(np.frombuffer(unpack_sal1(chunk.sal1)[2], dtype="<i2"))
    return np.concatenate(out)


def test_streamed_pieces_join_without_inserted_silence():
    worker = AvatarForcingWorker(_FakeRunner)
    try:
        worker.wait_ready(timeout=5.0)
        # Real Chatterbox sizes: 16 tokens (0.64 s), then 28 tokens (1.12 s) each.
        pieces = [_piece(0.64, 11), _piece(1.12, 22), _piece(1.12, 33), _piece(0.50, 44)]
        stream = worker.begin_speech_stream()
        for p44, p16 in pieces:
            worker.enqueue_speech_stream(stream, p44, p16)
        worker.end_speech_stream(stream)

        spoken = np.concatenate([np.frombuffer(p[0], dtype="<i2") for p in pieces])
        n_blocks = -(-spoken.size // BLOCK_44K)
        heard = _drain_speech(worker, n_blocks)
        assert np.array_equal(heard[: spoken.size], spoken)
        assert not heard[spoken.size :].any()
        assert worker.next_chunk(timeout=5.0).speech is False
    finally:
        worker.shutdown()


def test_open_stream_waits_for_next_piece_instead_of_idle():
    worker = AvatarForcingWorker(_FakeRunner)
    try:
        worker.wait_ready(timeout=5.0)
        stream = worker.begin_speech_stream()
        # Before the first full block exists, idle video must keep flowing.
        assert worker.next_chunk(timeout=5.0).speech is False
        worker.enqueue_speech_stream(stream, *_piece(0.4, 11))
        _drain_speech(worker, 1)

        def _late() -> None:
            time.sleep(0.25)
            worker.enqueue_speech_stream(stream, *_piece(0.4, 22))
            worker.end_speech_stream(stream)

        t = threading.Thread(target=_late)
        t.start()
        assert _drain_speech(worker, 1)[0] == 22
        t.join()
    finally:
        worker.shutdown()


def test_barge_in_discards_open_stream_and_does_not_block_idle():
    worker = AvatarForcingWorker(_FakeRunner)
    try:
        worker.wait_ready(timeout=5.0)
        stream = worker.begin_speech_stream()
        worker.enqueue_speech_stream(stream, *_piece(0.64, 11))
        worker.barge_in()
        t0 = time.monotonic()
        assert worker.next_chunk(timeout=5.0).speech is False
        assert time.monotonic() - t0 < 0.5
        assert worker.enqueue_speech_stream(stream, *_piece(1.12, 22)) == 0
        assert worker.end_speech_stream(stream) == 0
        assert worker.next_chunk(timeout=5.0).speech is False
    finally:
        worker.shutdown()


def test_early_pieces_are_small_so_playback_does_not_starve():
    from halolive.engine.chatterbox_voice import chunk_token_target

    sizes = [chunk_token_target(i, first_n=16, next_n=28) for i in range(5)]
    assert sizes == [16, 14, 14, 28, 28]
    # A configured steady size below the ramp size is respected.
    assert chunk_token_target(1, first_n=16, next_n=12) == 12
