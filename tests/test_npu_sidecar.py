# SPDX-License-Identifier: Apache-2.0
"""Tests for AMD XDNA2 NPU sidecar integration (FastFlowLM qwen3.5:2b + whisper-v3:turbo)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest


def _make_wav(seconds: float = 0.25, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


class _FakeNpuState:
    def __init__(self) -> None:
        self.models = ["qwen3.5:2b", "whisper-v3:turbo"]
        self.chat_requests: list[dict[str, Any]] = []
        self.asr_calls: int = 0
        self.chat_reply: str = '<think>internal</think>{"summary":"Discussed NPU offloading cleanly.","open_loops":"Deploy on strix1","topics":"npu, strixhalo"}'
        self.vision_reply: str = "A developer holding a black USB webcam up to the lens."
        self.briefing_reply: str = "Good morning. Your Strix lab GPU is cool at 48 degrees Celsius with 84.2 gigabytes free."
        self.asr_text: str = "Testing NPU whisper sidecar."
        self.fail_chat: bool = False
        self.fail_asr: bool = False


def _start_fake_npu_server() -> tuple[ThreadingHTTPServer, str, _FakeNpuState]:
    state = _FakeNpuState()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": m} for m in state.models]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n)
            if self.path == "/v1/chat/completions":
                if state.fail_chat:
                    self.send_response(503)
                    self.end_headers()
                    return
                req = json.loads(raw.decode("utf-8"))
                state.chat_requests.append(req)
                msgs = req.get("messages") or []
                is_vision = any(isinstance(m.get("content"), list) for m in msgs)
                is_brief = any("Rewrite these exact facts" in str(m.get("content") or "") for m in msgs)
                if is_vision:
                    reply = state.vision_reply
                elif is_brief:
                    reply = state.briefing_reply
                else:
                    reply = state.chat_reply
                body = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/audio/transcriptions":
                if state.fail_asr:
                    self.send_response(503)
                    self.wfile.write(b"asr down")
                    self.end_headers()
                    return
                state.asr_calls += 1
                assert b"audio.wav" in raw
                body = json.dumps({"text": state.asr_text}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}", state


def test_npu_sidecar_status_chat_vision_briefing_and_stt(monkeypatch):
    from halolive.engine import npu_sidecar as ns

    ns.reset_npu_cache()
    monkeypatch.delenv("HALOLIVE_NPU_URL", raising=False)
    st_unconf = ns.npu_status(force=True)
    assert st_unconf["configured"] is False
    assert st_unconf["reachable"] is False
    assert ns.npu_stack_label() == "Not configured"

    srv, url, state = _start_fake_npu_server()
    try:
        monkeypatch.setenv("HALOLIVE_NPU_URL", f"{url}/v1")
        ns.reset_npu_cache()
        st = ns.npu_status(force=True)
        assert st["configured"] is True
        assert st["reachable"] is True
        assert st["url"] == url
        assert st["has_llm"] is True
        assert st["has_asr"] is True
        assert "XDNA2 NPU" in ns.npu_stack_label()

        # Chat strips <think> blocks
        reply = ns.npu_chat([{"role": "user", "content": "Hello"}])
        assert reply is not None and "<think>" not in reply
        assert "Discussed NPU offloading cleanly." in reply

        # Multimodal vision description
        png_1x1_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
        vdesc = ns.npu_describe_image(png_1x1_b64, prompt="What am I holding?")
        assert vdesc == state.vision_reply
        last_req = state.chat_requests[-1]
        assert isinstance(last_req["messages"][0]["content"], list)
        assert last_req["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

        # Briefing polish + bounds fallback
        polished = ns.npu_polish_briefing("strix1 GPU 48 degrees Celsius, 84.2 GB free.", kind="morning")
        assert polished == state.briefing_reply
        state.fail_chat = True
        assert ns.npu_polish_briefing("raw factual briefing", kind="morning") is None
        state.fail_chat = False

        # NPU Whisper transcription
        asr = ns.npu_transcribe_wav(_make_wav(0.5))
        assert asr["backend"] == "npu"
        assert asr["device"] == "xdna2_npu"
        assert asr["text"] == state.asr_text
        assert asr["audio_seconds"] == pytest.approx(0.5, abs=0.05)
        assert state.asr_calls == 1
    finally:
        srv.shutdown()
        ns.reset_npu_cache()


def test_capabilities_npu_policy_and_memory_proactive_offload(tmp_path, monkeypatch):
    from halolive.engine import npu_sidecar as ns
    from halolive.mind import memory as mem
    from halolive.mind.capabilities import load_capabilities, update_capabilities
    from halolive.mind.proactive import compose_briefing_text

    cap_file = tmp_path / "caps.json"
    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(cap_file))

    defaults = load_capabilities()
    assert defaults["npu"]["enabled"] is True
    assert defaults["npu"]["vision_offload"] == "off"
    assert defaults["npu"]["stt_mode"] == "auto"

    updated = update_capabilities({"npu": {"vision_offload": "all", "stt_mode": "npu"}})
    assert updated["npu"]["vision_offload"] == "all"
    assert updated["npu"]["stt_mode"] == "npu"
    assert updated["npu"]["memory_summaries"] is True

    srv, url, state = _start_fake_npu_server()
    try:
        monkeypatch.setenv("HALOLIVE_NPU_URL", url)
        monkeypatch.delenv("HALOLIVE_MIND_URL", raising=False)
        ns.reset_npu_cache()

        # Episodic summary prefers NPU sidecar when enabled & reachable
        mem.record_conversation_turn("Test NPU memory", "Using qwen3.5:2b sidecar.", session_id="npu-ep-1")
        sum_res = mem.summarize_session_now(session_id="npu-ep-1", entity="amanda")
        assert sum_res["ok"] is True
        assert sum_res["summarizer"] == "npu"
        eps = mem.list_episodes(entity="amanda")
        assert any(ep["session_id"] == "npu-ep-1" and ep["summary"] == "Discussed NPU offloading cleanly." for ep in eps)

        # Disable memory_summaries -> deterministic fallback
        update_capabilities({"npu": {"memory_summaries": False}})
        mem.record_conversation_turn("Second turn", "Fallback summary check.", session_id="npu-ep-2")
        sum_fb = mem.summarize_session_now(session_id="npu-ep-2", entity="amanda")
        assert sum_fb["ok"] is True
        assert sum_fb["summarizer"] == "fallback"

        # Proactive briefing polished via NPU
        monkeypatch.setattr("halolive.mind.tools.search.get_weather", lambda _q: {"ok": True, "location": "Mobile", "temp_f": 62, "conditions": "clear", "rain_chance_pct": 0})
        monkeypatch.setattr("halolive.mind.tools.telemetry.get_lab_status", lambda _q: {"ok": True, "host": "strix1", "gpu_edge_temp_c": 48, "gtt_free_gib": 84.2})
        monkeypatch.setattr("halolive.mind.tools.workbench.get_project_progress", lambda _q: {"ok": False})
        brief = compose_briefing_text("morning")
        assert brief == state.briefing_reply
    finally:
        srv.shutdown()
        ns.reset_npu_cache()


def test_rocm_backend_stt_routing_and_server_npu_endpoints(tmp_path, monkeypatch):
    from halolive.engine import hip_nemo, npu_sidecar as ns
    from halolive.engine.backends import RocmBackend
    from halolive.engine.interface import BackendNotReady
    from halolive.engine.server import serve
    from halolive.mind.capabilities import update_capabilities
    from urllib.request import Request, urlopen

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    srv, url, state = _start_fake_npu_server()
    try:
        monkeypatch.setenv("HALOLIVE_NPU_URL", url)
        ns.reset_npu_cache()

        backend = RocmBackend()
        wav = _make_wav(0.3)

        # Parakeet fails -> auto mode seamlessly falls back to NPU Whisper
        monkeypatch.setattr(hip_nemo, "transcribe_wav", lambda _w: (_ for _ in ()).throw(BackendNotReady("no rocm parakeet")))
        auto_res = backend.transcribe(wav)
        assert auto_res["backend"] == "npu"
        assert auto_res["text"] == state.asr_text

        # Parakeet healthy -> auto mode uses Parakeet for ultra-low latency
        monkeypatch.setattr(hip_nemo, "transcribe_wav", lambda _w: {"text": "parakeet fast", "backend": "rocm", "seconds": 0.1})
        fast_res = backend.transcribe(wav)
        assert fast_res["backend"] == "rocm"
        assert fast_res["text"] == "parakeet fast"

        # Explicit NPU override bypasses Parakeet
        npu_only = backend.transcribe(wav, backend="npu")
        assert npu_only["backend"] == "npu"

        # Health surface exposes NPU stack + status
        h = backend.health()
        assert h["npu"]["reachable"] is True
        assert "XDNA2 NPU" in h["stack"]["npu"]

        # EngineServer /v1/npu/status, /v1/npu/describe, and /v1/audio/transcriptions?backend=npu
        update_capabilities({"npu": {"vision_offload": "camera"}})
        eng = serve(backend, "127.0.0.1", 0)
        port = eng.server_address[1]
        th = threading.Thread(target=eng.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/npu/status", timeout=5) as r:
                st_out = json.loads(r.read().decode("utf-8"))
            assert st_out["ok"] is True
            assert st_out["reachable"] is True

            img_b64 = base64.b64encode(b"\xff\xd8\xff\xe0fakejpeg").decode("ascii")
            req_desc = Request(
                f"http://127.0.0.1:{port}/v1/npu/describe",
                data=json.dumps({"image_b64": img_b64, "prompt": "Describe object"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_desc, timeout=5) as r:
                desc_out = json.loads(r.read().decode("utf-8"))
            assert desc_out["ok"] is True
            assert desc_out["description"] == state.vision_reply

            req_asr = Request(
                f"http://127.0.0.1:{port}/v1/audio/transcriptions?backend=npu",
                data=wav,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with urlopen(req_asr, timeout=5) as r:
                asr_out = json.loads(r.read().decode("utf-8"))
            assert asr_out["backend"] == "npu"
            assert asr_out["text"] == state.asr_text
        finally:
            eng.shutdown()
            eng.server_close()
    finally:
        srv.shutdown()
        ns.reset_npu_cache()


def test_gateway_vision_offload_respects_camera_vs_screen_policy(tmp_path, monkeypatch):
    from halolive.engine import npu_sidecar as ns
    from halolive.gateway_launcher import _install_cascade_hooks
    from halolive.mind.capabilities import update_capabilities

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    srv, url, state = _start_fake_npu_server()
    try:
        monkeypatch.setenv("HALOLIVE_NPU_URL", url)
        ns.reset_npu_cache()
        update_capabilities({"npu": {"enabled": True, "vision_offload": "off"}})

        captured_calls: list[dict[str, Any]] = []

        class _FakeAdapter:
            async def stream_turn(self, user_text: str, *, system_hint: str = "", history=None, snapshot_b64=None, cancel_event=None, **extra):
                captured_calls.append({"user_text": user_text, "system_hint": system_hint, "snapshot_b64": snapshot_b64})
                yield {"type": "done"}

        class _FakeBridge:
            def __init__(self) -> None:
                self.adapter = _FakeAdapter()
                self._latest_cam_b64 = base64.b64encode(b"\xff\xd8\xff\xe0camframe").decode("ascii")
                self._latest_cam_at = 9e12
                self._halolive_screen_box = {
                    "image_b64": base64.b64encode(b"\xff\xd8\xff\xe0screenframe").decode("ascii"),
                    "ts": 9e12,
                    "active_app": "Terminal",
                    "window_title": "pytest",
                }

            def ingest_mic_pcm16k(self, *_a, **_kw):
                return None

            async def barge_in(self, *_a, **_kw):
                return None

            async def broadcast(self, *_a, **_kw):
                return None

        bridge = _FakeBridge()
        _install_cascade_hooks(bridge, None)

        async def _run() -> None:
            # 0. Default Hybrid ("off") mode -> keeps camera frame on fast 35B iGPU LLM!
            async for _ in bridge.adapter.stream_turn("What am I holding in my hand?"):
                pass
            update_capabilities({"npu": {"enabled": True, "vision_offload": "camera"}})
            # 1. Camera question in "camera" mode -> offloaded to NPU, snapshot_b64 stripped from main GPU LLM!
            async for _ in bridge.adapter.stream_turn("What am I holding in my hand?"):
                pass
            # 2. Screen question in "camera" mode -> keeps high-res screenshot on main 35B LLM!
            async for _ in bridge.adapter.stream_turn("What error is on my screen?"):
                pass

        asyncio.run(_run())
        assert len(captured_calls) == 3
        assert captured_calls[0]["snapshot_b64"] is not None
        assert "Live NPU" not in captured_calls[0]["system_hint"]

        assert captured_calls[1]["snapshot_b64"] is None
        assert state.vision_reply in captured_calls[1]["system_hint"]
        assert "Live NPU camera vision observation" in captured_calls[1]["system_hint"]

        assert captured_calls[2]["snapshot_b64"] is not None
        assert "Live NPU" not in captured_calls[2]["system_hint"]
    finally:
        srv.shutdown()
        ns.reset_npu_cache()


def test_npu_telemetry_and_gpu_busy_pct(tmp_path, monkeypatch):
    from halolive.engine import npu_sidecar as ns

    busy_file = tmp_path / "gpu_busy_percent"
    busy_file.write_text("42\n", encoding="utf-8")
    monkeypatch.setattr(ns, "_GPU_BUSY_GLOB", str(busy_file))
    assert ns.read_gpu_busy_pct() == 42

    srv, url, _state = _start_fake_npu_server()
    try:
        monkeypatch.setenv("HALOLIVE_NPU_URL", url)
        ns.reset_npu_cache()
        assert ns.npu_telemetry()["total_calls"] == 0

        # Populate status cache before making calls
        st0 = ns.npu_status(force=True)
        assert st0["telemetry"]["total_calls"] == 0
        assert st0["gpu_busy_pct"] == 42

        assert ns.npu_chat([{"role": "user", "content": "hi"}]) is not None
        assert ns.npu_describe_image(base64.b64encode(b"\xff\xd8\xff\xe0img").decode("ascii")) is not None
        assert ns.npu_polish_briefing("GPU is 55C, 80 GiB free, 3 builds running cleanly.") is not None
        assert ns.npu_transcribe_wav(_make_wav())["backend"] == "npu"

        telem = ns.npu_telemetry()
        assert telem["total_calls"] == 4
        assert telem["chat_calls"] == 1
        assert telem["vision_calls"] == 1
        assert telem["briefing_calls"] == 1
        assert telem["asr_calls"] == 1
        assert telem["errors"] == 0
        assert telem["last_op"] == "asr"
        assert telem["last_ms"] is not None and telem["last_ms"] >= 0

        # Cached status hit must still return fresh telemetry and gpu_busy_pct
        busy_file.write_text("17\n", encoding="utf-8")
        st_cached = ns.npu_status(force=False)
        assert st_cached["telemetry"]["total_calls"] == 4
        assert st_cached["gpu_busy_pct"] == 17
        assert "4 calls" in ns.npu_stack_label()

        # Missing sysfs file -> None
        monkeypatch.setattr(ns, "_GPU_BUSY_GLOB", str(tmp_path / "does_not_exist_*"))
        assert ns.read_gpu_busy_pct() is None
    finally:
        srv.shutdown()
        ns.reset_npu_cache()
