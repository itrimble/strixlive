# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for all 7 StrixLive v0.4 presence & duplex pillars."""

from __future__ import annotations

import base64
import io
import json
import math
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from halolive.engine.backends import MockBackend
from halolive.engine.chatterbox_voice import _crossfade_join
from halolive.engine.prosody import (
    BackchannelController,
    analyze_user_prosody,
    format_prosody_hint,
)
from halolive.engine.server import serve
from halolive.engine.tts import polish_speech_audio, streaming_tts_enabled
from halolive.mind.capabilities import load_capabilities, update_capabilities
from halolive.s2s.duplex_router import (
    VALID_BRAIN_MODES,
    active_brain_mode,
    duplex_status,
    hangout_system_hint,
    try_omni_audio_turn,
)
from halolive.turn_detector import (
    N_FRAMES,
    N_MELS,
    SmartTurnV3Detector,
    pcm16_or_wav_to_float16k,
    whisper_log_mel_8s,
)
from halolive.video.avatarforcing_worker import AvatarForcingWorker, BLOCK_FRAMES, BLOCK_PCM16_SAMPLES
from halolive.video.gs3d_bridge import GS3DExternalRunner, video_backends_catalog
from halolive.video.presence_tracker import VisualPresenceTracker, _detect_oscillation


def _make_wav_16k(samples_f32: np.ndarray) -> bytes:
    pcm = (np.clip(samples_f32, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm)
    return buf.getvalue()


class _FakeReactiveRunner:
    """Deterministic test runner verifying Pillar 1 reactive kwargs & speech preemption."""

    block_frames = BLOCK_FRAMES

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.motion_calls = 0

    def encode_audio_16k(self, pcm_16k: np.ndarray) -> np.ndarray:
        n = max(BLOCK_FRAMES, int(math.ceil(len(pcm_16k) * 25 / 16000)))
        return np.ones((1, n, 512), dtype=np.float32) * float(np.mean(np.abs(pcm_16k)) + 0.1)

    def silence_slice(self, phase: int, length: int) -> tuple[np.ndarray, int]:
        return np.zeros((1, length, 512), dtype=np.float32), (phase + length) % 125

    def encode_user_frame_motion(self, frame_rgb: np.ndarray, *, repeat_frames: int = BLOCK_FRAMES) -> np.ndarray:
        self.motion_calls += 1
        return np.ones((1, repeat_frames, 512), dtype=np.float32) * 0.25

    def step_block(
        self,
        avatar_wa_10: Any,
        *,
        user_wa_10: Any | None = None,
        user_motion_10: Any | None = None,
        reactive: bool = False,
        block_idx: int = 0,
        sync_timing: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del avatar_wa_10, sync_timing
        self.calls.append(
            {
                "reactive": bool(reactive),
                "has_user_wa": user_wa_10 is not None,
                "has_user_motion": user_motion_10 is not None,
                "block_idx": block_idx,
            }
        )
        fill = 180 if reactive else 64
        rgb = np.full((BLOCK_FRAMES, 512, 512, 3), fill, dtype=np.uint8)
        return rgb, {"total_s": 0.015, "fps": 66.0, "decode_s": 0.005, "flow_s": 0.010}


# ---- Pillar 1: Native Reactive Listening ----

def test_pillar1_reactive_listening_worker_and_preemption() -> None:
    runner = _FakeReactiveRunner()
    worker = AvatarForcingWorker(lambda: runner, idle_mode="loop", idle_blocks=1)
    try:
        worker.wait_ready(timeout=5.0)
        worker.set_reactive_listening(True)
        user_pcm = np.sin(np.linspace(0, 40 * np.pi, BLOCK_PCM16_SAMPLES, dtype=np.float32)) * 0.3
        user_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
        assert worker.push_user_listen_audio(user_pcm, user_frame_rgb=user_rgb) is True

        # Wait briefly for reactive block to render
        deadline = time.monotonic() + 3.0
        while worker.reactive_stats()["blocks"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        st = worker.reactive_stats()
        assert st["enabled"] is True
        assert st["blocks"] >= 1
        assert runner.motion_calls >= 1
        assert any(c["reactive"] and c["has_user_wa"] and c["has_user_motion"] for c in runner.calls)

        chunk = worker.next_chunk()
        assert chunk.speech is False
        assert chunk.note == "reactive:listen"

        # Disabling reactive listening drops incoming audio cleanly
        worker.set_reactive_listening(False)
        assert worker.push_user_listen_audio(user_pcm) is False
    finally:
        worker.shutdown()


# ---- Pillar 2: Pipecat Smart Turn v3.2 CPU ONNX ----

def test_pillar2_whisper_log_mel_shape_and_alignment() -> None:
    t = np.linspace(0, 1.0, 16000, dtype=np.float32)
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    mel = whisper_log_mel_8s(sig)
    assert mel.shape == (1, N_MELS, N_FRAMES)
    assert mel.dtype == np.float32
    assert np.isfinite(mel).all()
    # Signal sits at the RIGHT edge (last 1s = last 100 frames) vs left silence padding
    left_energy = float(np.mean(mel[0, :, :200]))
    right_energy = float(np.mean(mel[0, :, -100:]))
    assert right_energy > left_energy + 0.15


def test_pillar2_smart_turn_graceful_fallback_when_missing(tmp_path: Path) -> None:
    det = SmartTurnV3Detector(model_path=tmp_path / "missing.onnx")
    assert det.available is False
    res = det.predict(np.zeros(16000, dtype=np.float32))
    assert res["available"] is False
    assert res["complete"] is True  # Safe fail-open commit


def test_pillar2_wav_decoder_roundtrip() -> None:
    sig = 0.4 * np.sin(np.linspace(0, 20 * np.pi, 8000, dtype=np.float32))
    wav = _make_wav_16k(sig)
    out = pcm16_or_wav_to_float16k(wav)
    assert out.shape == (8000,)
    assert abs(float(np.max(np.abs(out))) - 0.4) < 0.02


# ---- Pillar 3: True Streaming TTS + Crossfade ----

def test_pillar3_crossfade_join_continuity() -> None:
    prev = np.ones(512, dtype=np.float32)
    nxt = np.full(512, -1.0, dtype=np.float32)
    joined = _crossfade_join(prev, nxt, fade_samples=128)
    assert joined.shape == nxt.shape
    # First sample matches prev (+1), transitions smoothly to -1 by sample 128
    assert joined[0] > 0.95
    assert abs(float(joined[64])) < 0.1
    assert joined[128] == pytest.approx(-1.0)


def test_pillar3_streaming_tts_env_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALOLIVE_TTS_STREAMING", "0")
    assert streaming_tts_enabled("chatterbox") is False
    monkeypatch.setenv("HALOLIVE_TTS_STREAMING", "1")
    assert streaming_tts_enabled("kokoro") is False


# ---- Pillar 4: CPU Visual Presence, Gaze, Nod/Shake & NPU Glance ----

def test_pillar4_presence_tracker_cpu_and_npu_glance() -> None:
    npu_calls: list[tuple[str, str]] = []

    def _fake_npu(img_b64: str, prompt: str) -> str:
        npu_calls.append((img_b64[:12], prompt[:24]))
        return "Caller sitting at a bright desk with a blue mug."

    tracker = VisualPresenceTracker(npu_cooldown_s=0.05, npu_describer=_fake_npu)
    frame = np.full((180, 240, 3), 90, dtype=np.uint8)
    res = tracker.observe_frame(frame, frame_b64="ZmFrZQ==", allow_npu_glance=True)
    assert res["ok"] is True
    assert res["latency_ms"] < 250.0
    assert res["npu_triggered"] is True

    deadline = time.monotonic() + 2.0
    while tracker.status()["ambient_npu_calls"] < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    st = tracker.status()
    assert st["ambient_npu_calls"] == 1
    assert "blue mug" in st["ambient_scene_note"]
    ctx = tracker.prompt_context()
    assert "blue mug" in ctx


def test_pillar4_oscillation_nod_detector() -> None:
    assert _detect_oscillation([0.50, 0.56, 0.49, 0.57, 0.48, 0.55], min_amp=0.03) is True
    assert _detect_oscillation([0.50, 0.505, 0.502, 0.504, 0.501], min_amp=0.03) is False


# ---- Pillar 5: CPU Acoustic Prosody, Backchanneling & Audio Polish ----

def test_pillar5_prosody_excited_vs_quiet_and_backchannel() -> None:
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), dtype=np.float32)
    # Quiet low-energy flat tone
    quiet_wav = _make_wav_16k(0.015 * np.sin(2.0 * np.pi * 150.0 * t))
    q_res = analyze_user_prosody(quiet_wav)
    assert q_res["tone"] == "quiet"
    assert q_res["suggested_mood"] == "soft"
    assert "quiet" in format_prosody_hint(q_res)

    # Excited high-energy, pitch-modulated, syllabic bursts
    mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.5 * t)
    f_inst = 150.0 + 95.0 * np.sin(2.0 * np.pi * 2.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
    excited_wav = _make_wav_16k(0.35 * mod * np.sin(phase))
    e_res = analyze_user_prosody(excited_wav)
    assert e_res["tone"] in ("excited", "laughing", "emphatic", "rushed")
    assert e_res["latency_ms"] < 100.0

    # Backchannel controller only triggers after min_speech_s and respects cooldown
    bc = BackchannelController(min_speech_s=3.0, cooldown_s=10.0)
    assert bc.maybe_trigger_on_incomplete_pause(utterance_dur_s=1.0) is None
    assert bc.maybe_trigger_on_incomplete_pause(utterance_dur_s=4.5) == "nod"
    assert bc.maybe_trigger_on_incomplete_pause(utterance_dur_s=5.0) is None  # cooldown
    assert bc.status()["triggers"] == 1


def test_pillar5_audio_polish_leveling_and_peak_limit() -> None:
    sr = 24000
    t = np.linspace(0, 0.5, sr // 2, dtype=np.float32)
    quiet = 0.03 * np.sin(2.0 * np.pi * 240.0 * t)
    polished_q = polish_speech_audio(quiet, sample_rate=sr, add_room_tone=True)
    # Boosted toward target RMS (capped at 2x = +6 dB)
    assert float(np.sqrt(np.mean(polished_q**2))) > float(np.sqrt(np.mean(quiet**2))) * 1.5

    hot = 1.4 * np.sin(2.0 * np.pi * 240.0 * t)
    polished_h = polish_speech_audio(hot, sample_rate=sr, peak_limit_db=-1.0, add_room_tone=False)
    assert float(np.max(np.abs(polished_h))) <= 0.91


# ---- Pillar 6: Client WebGL CAS & Studio Backdrop Asset Integrity ----

def test_pillar6_ui_visual_enhance_module_present() -> None:
    from halolive.gateway_launcher import _load_studio_overlay_js

    js = _load_studio_overlay_js()
    assert "initVisualEnhance" in js
    assert "strixEnhanceCanvas" in js
    assert "strix-ambient-backdrop" in js
    assert "strix:presence-updated" in js
    assert "strixModePill" in js
    assert "strixStateChip" in js
    assert "strixSharpSlider" in js
    assert 'data-acc-tab="presence"' in js
    assert "pushBrowserPresenceFrame" in js


# ---- Pillar 7: Hangout/Omni Duplex Router & 3DGS Bridge ----

def test_pillar7_duplex_modes_and_gs3d_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    caps_path = tmp_path / "caps.json"
    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(caps_path))
    monkeypatch.delenv("HALOLIVE_BRAIN_MODE", raising=False)
    monkeypatch.delenv("HALOLIVE_OMNI_URL", raising=False)

    assert active_brain_mode() == "cascade"
    update_capabilities({"presence": {"brain_mode": "hangout"}})
    assert active_brain_mode() == "hangout"
    assert "Hangout mode" in hangout_system_hint()

    update_capabilities({"presence": {"brain_mode": "omni"}})
    st = duplex_status()
    assert st["brain_mode"] == "omni"
    assert st["valid_modes"] == list(VALID_BRAIN_MODES)
    # Without HALOLIVE_OMNI_URL or moshi, effective_mode gracefully falls back to hangout
    if not st["moshi_installed"]:
        assert st["effective_mode"] == "hangout"
    assert try_omni_audio_turn(b"") is None

    # 3DGS bridge runner audio packing + backend catalog
    gs = GS3DExternalRunner(endpoint_url="")
    packed = gs.encode_audio_16k(np.zeros(6400, dtype=np.float32))
    assert packed.shape == (1, 10, 640)
    cat = video_backends_catalog("avatarforcing")
    assert cat["ok"] is True
    assert any(b["id"] == "gs3d_bridge" for b in cat["backends"])


# ---- End-to-End Engine HTTP API Integration ----

def test_v04_presence_and_video_backend_http_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    srv = serve(MockBackend(), "127.0.0.1", 0)
    port = srv.server_address[1]
    import threading

    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/v1/presence/status", timeout=5) as r:
            pres = json.loads(r.read().decode("utf-8"))
        assert pres["ok"] is True
        assert pres["amd_verified"] is False
        assert "reactive_listening" in pres
        assert "smart_turn" in pres
        assert "visual_presence" in pres
        assert "duplex" in pres

        with urllib.request.urlopen(f"{base}/v1/video/backends", timeout=5) as r:
            vb = json.loads(r.read().decode("utf-8"))
        assert vb["ok"] is True
        assert len(vb["backends"]) >= 3

        # Capabilities presence roundtrip (including sharpness & backdrop theme)
        req = urllib.request.Request(
            f"{base}/v1/capabilities",
            data=json.dumps(
                {
                    "presence": {
                        "brain_mode": "hangout",
                        "webgl_enhance": False,
                        "webgl_sharpness": 0.48,
                        "backdrop_theme": "evening",
                    }
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            cap_res = json.loads(r.read().decode("utf-8"))
        assert cap_res["presence"]["brain_mode"] == "hangout"
        assert cap_res["presence"]["webgl_enhance"] is False
        assert cap_res["presence"]["webgl_sharpness"] == pytest.approx(0.48)
        assert cap_res["presence"]["backdrop_theme"] == "evening"
        assert load_capabilities()["presence"]["brain_mode"] == "hangout"
    finally:
        srv.shutdown()
        srv.server_close()
