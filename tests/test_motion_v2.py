# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Motion Forge v2 (pose matching, cache invalidation, UI mood fix & controls)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from halolive.engine.backends import RocmBackend
from halolive.gateway_launcher import rebrand_index_html
from halolive.video.avatarforcing_worker import AvatarForcingWorker
from halolive.video.motion_forge import MotionForgeEngine, write_mp4_rgb24
from halolive.video.pose_match import (
    analyze_pilot_gesture,
    extract_frame_pose,
    pose_distance,
    select_best_entry_index,
    trim_to_block_multiple,
)


def test_pose_match_and_trim_to_block_multiple() -> None:
    arr = np.zeros((27, 64, 64, 3), dtype=np.uint8)
    for i in range(27):
        arr[i, :, :, 0] = i
    trimmed = trim_to_block_multiple(arr, block_frames=10)
    assert trimmed.shape[0] == 20
    assert trimmed[-1, 0, 0, 0] == 19  # trimmed, not freeze-padded

    p1 = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "left_eye": 0.25, "right_eye": 0.25, "mouth": 0.02, "cx": 0.5, "cy": 0.45}
    p2 = {"yaw": 0.35, "pitch": 0.0, "roll": 0.0, "left_eye": 0.25, "right_eye": 0.25, "mouth": 0.02, "cx": 0.5, "cy": 0.45}
    assert pose_distance(p1, p1) == 0.0
    assert pose_distance(p1, p2) > 1.0
    assert select_best_entry_index(p1, [p2, p1, p2]) == 1

    wink_poses = [
        {"yaw": 0.0, "pitch": 0.0, "left_eye": 0.28, "right_eye": 0.28, "mouth": 0.02},
        {"yaw": 0.0, "pitch": 0.0, "left_eye": 0.04, "right_eye": 0.28, "mouth": 0.02},
        {"yaw": 0.0, "pitch": 0.0, "left_eye": 0.28, "right_eye": 0.28, "mouth": 0.02},
    ] * 3 + [{"yaw": 0.0, "pitch": 0.0, "left_eye": 0.28, "right_eye": 0.28, "mouth": 0.02}]
    stats = analyze_pilot_gesture(wink_poses)
    assert stats["block_aligned"] is True
    assert stats["max_eye_asymmetry"] >= 0.20

    # Synthetic RGB frame still returns finite pose dict cleanly.
    fp = extract_frame_pose(np.full((128, 128, 3), 120, dtype=np.uint8))
    assert "yaw" in fp and "pitch" in fp


def test_motion_forge_variants_rollback_and_cache_invalidation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HALOLIVE_MOTION_CLIPS_DIR", str(tmp_path / "clips"))
    forge = MotionForgeEngine()

    clip_dir = tmp_path / "clips" / "amanda"
    frames_ltx = np.full((20, 64, 64, 3), 40, dtype=np.uint8)
    frames_lp = np.full((20, 64, 64, 3), 190, dtype=np.uint8)

    write_mp4_rgb24(frames_ltx, clip_dir / "wink.mp4")
    write_mp4_rgb24(frames_lp, clip_dir / "wink__lp_v1.mp4")
    (clip_dir / "wink__lp_v1.meta.json").write_text(
        json.dumps({"renderer": "liveportrait", "pose_matched": True, "variant": "lp_v1"}),
        encoding="utf-8",
    )

    sel = forge.select_variant("amanda", "wink", "lp_v1")
    assert sel["ok"] is True
    assert (clip_dir / "rollback_ltx" / "wink.mp4").is_file()
    listed = forge.list_clips("amanda")
    wink_entry = next(c for c in listed["standard"] if c["id"] == "wink")
    assert wink_entry["renderer"] == "liveportrait"
    assert wink_entry["has_rollback"] is True
    assert len(wink_entry["variants"]) == 1

    # RocmBackend cache invalidates automatically when mtime/content updates.
    backend = RocmBackend()
    backend._entity = "amanda"
    loaded1, pm1 = backend._load_cached_clip_frames("amanda", "wink")
    assert pm1 is True
    assert len(loaded1) == 20

    rb = backend.rollback_motion_clip({"entity": "amanda", "clip_id": "wink"})
    assert rb["ok"] is True
    # Bump mtime explicitly in case filesystem ticks match within 1ms
    p = clip_dir / "wink.mp4"
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    loaded2, pm2 = backend._load_cached_clip_frames("amanda", "wink")
    assert pm2 is False
    assert np.frombuffer(loaded2[0], dtype=np.uint8).mean() < 100.0


def test_repeat_avoidance_and_pose_matched_enqueue(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HALOLIVE_MOTION_CLIPS_DIR", str(tmp_path / "clips"))
    clip_dir = tmp_path / "clips" / "amanda"
    for cid in ("idle-warm", "idle-warm-b"):
        write_mp4_rgb24(np.full((20, 64, 64, 3), 80, dtype=np.uint8), clip_dir / f"{cid}.mp4")

    backend = RocmBackend()
    backend._entity = "amanda"
    backend._mood = "warm"
    picks = [backend._provide_idle_clip()[0] for _ in range(6)]
    assert picks[0] != picks[1]
    assert set(picks) == {"idle-warm", "idle-warm-b"}

    # Worker enqueue with 24 frames + pose_matched trims excess to 20 instead of padding frozen frames.
    class _DummyWorker(AvatarForcingWorker):
        def __init__(self) -> None:
            import collections
            import threading

            self._lock = threading.Lock()
            self._cv = threading.Condition(self._lock)
            self._wake = threading.Event()
            self._stop = threading.Event()
            self._motion_out = collections.deque()
            self._last_emitted_frame = None
            self._idle_loop_first_frame = None
            self._active_clip = None
            self._last_idle_clip_at = 0.0

    w = _DummyWorker()
    raw = [np.full((512, 512, 3), 128, dtype=np.uint8).tobytes() for _ in range(24)]
    queued_frames = w.enqueue_motion_clip(raw, "wink", pose_matched=True)
    assert queued_frames == 20


def test_rebrand_fixes_soft_mood_and_injects_memory_and_motion_v2() -> None:
    sample_html = (
        "<html><head><title>SparkLive</title><style>body{}</style></head><body>"
        '<div id="tabs"><button data-tab="express">Express</button><button data-tab="motion">Motion</button>'
        '<button data-tab="mind">Mind</button><button data-tab="engine">Engine</button></div>'
        '<div id="pane"></div><div id="pip"></div>'
        "<script>"
        'const ENGINE_MOOD = { thoughtful: "think", playful: "smug", excited: "amped", soft: "warm" };\n'
        'const studioMood = (m) => Object.keys(ENGINE_MOOD).find((k) => ENGINE_MOOD[k] === m && k !== "soft") || m;\n'
        "</script></body></html>"
    )
    out = rebrand_index_html(sample_html)
    assert "StrixLive" in out
    assert 'soft: "soft"' in out
    assert 'k !== "soft"' not in out
    assert 'data-tab="memory"' in out
    assert "strix-mv2-wrap" in out


def test_saved_take_preview_leaves_active_and_rollback_alone(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HALOLIVE_MOTION_CLIPS_DIR", str(tmp_path / "clips"))
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(tmp_path / "assets"))
    forge = MotionForgeEngine()
    folder = tmp_path / "clips" / "test"
    folder.mkdir(parents=True)
    for cid in ("smile", "laugh"):
        active = folder / f"{cid}.mp4"
        active.write_bytes(b"a" * 1200)
        take = folder / f"{cid}__alternate.mp4"
        take.write_bytes(b"b" * 1200)
        assert forge.preview_path("test", f"{cid}__alternate") == take
        assert forge.preview_path("test", f"{cid}__missing") is None
        assert forge.preview_path("test", cid) == active
        assert active.read_bytes() == b"a" * 1200
        assert forge.preview_path("test", cid, kind="rollback") is None
    html = rebrand_index_html("<html><head><style></style></head><body></body></html>")
    assert '"smile", "laugh"' in html
    assert 'id="mv2-variant"' in html
    assert 'id="mv2-use" disabled' in html
    assert '/v1/motion/v2/select_variant' in html
