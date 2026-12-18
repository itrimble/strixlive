# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the engine contract. No GPU and no model weights."""

from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from halolive.engine.backends import CpuBackend, MockBackend, RocmBackend, open_backend, solid_frame
from halolive.engine.interface import (
    FRAME_BYTES,
    SAMPLES_PER_FRAME,
    BackendNotReady,
    EngineError,
    pack_sal1,
    require_unverified,
    unpack_sal1,
)
from halolive.engine.server import serve


def test_sal1_roundtrip_matches_gateway_layout():
    frames = [solid_frame((1, 2, 3)), solid_frame((4, 5, 6))]
    pcm = b"\x01\x00" * (SAMPLES_PER_FRAME * 2)
    blob = pack_sal1(frames, pcm, speech=True)
    flags, rgb, got = unpack_sal1(blob)
    assert blob[:4] == b"SAL1"
    assert flags == 1
    assert len(rgb) == FRAME_BYTES * 2
    assert got == pcm
    assert rgb[:3] == b"\x01\x02\x03"


def test_mock_speak_then_barge_in_drops_the_chunk():
    engine = MockBackend()
    health = engine.health()
    assert health["amd_verified"] is False
    assert health["lip_sync"] is False
    assert health["capabilities"]["lip_sync"] is False
    assert health["capabilities"]["mock_media"] is True
    queued = engine.speak("Hello there", mood="warm")
    assert queued["lip_sync"] is False
    assert queued["amd_verified"] is False
    dropped = engine.barge_in()
    assert dropped["dropped_chunks"] == 1
    idle = engine.next_chunk()
    flags, _rgb, _pcm = unpack_sal1(idle.sal1)
    assert flags == 0
    assert idle.speech is False
    assert idle.lip_sync is False
    assert idle.amd_verified is False


def test_mock_next_chunk_is_speech_until_the_queue_empties():
    engine = MockBackend()
    engine.speak("A line", mood="curious")
    speech = engine.next_chunk()
    flags, rgb, pcm = unpack_sal1(speech.sal1)
    assert flags == 1
    assert speech.speech is True
    assert len(rgb) == FRAME_BYTES * 2
    assert len(pcm) == SAMPLES_PER_FRAME * 2 * 2
    idle = engine.next_chunk()
    assert idle.speech is False


def test_cpu_backend_does_not_claim_a_model():
    engine = CpuBackend()
    health = engine.health()
    assert health["backend"] == "cpu"
    assert health["tested_on"] == "cpu"
    assert "No neural model" in health["note"] or "no neural model" in health["note"].lower() or "synthetic" in health["note"].lower()
    assert health["models"]["flashhead"]["state"] == "not_loaded"
    assert health["models"]["flashhead"]["amd_verified"] is False


def test_rocm_backend_refuses_inference_even_without_torch(monkeypatch):
    try:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    except ImportError:
        pass
    from halolive.engine import kokoro_voice

    monkeypatch.setattr(kokoro_voice, "_PIPELINE", None)
    engine = RocmBackend()
    health = engine.health()
    assert health["backend"] == "rocm"
    assert health["amd_verified"] is False
    assert health["lip_sync"] is False
    assert health["presence_ready"] is False
    assert health["target_arch"] == "gfx1151"
    assert health["capabilities"]["mock_media"] is False
    assert health["torch"]["amd_verified"] is False
    try:
        engine.speak("hello", mood="warm")
        raise AssertionError("speak should refuse")
    except BackendNotReady as exc:
        assert exc.status == 501
    try:
        engine.next_chunk()
        raise AssertionError("next_chunk should refuse")
    except BackendNotReady:
        pass
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 1600)
    try:
        engine.transcribe(buf.getvalue())
        raise AssertionError("transcribe should refuse")
    except BackendNotReady:
        pass


def test_unknown_backend_and_empty_text():
    try:
        open_backend("cuda")
        raise AssertionError("cuda is not a backend")
    except EngineError:
        pass
    try:
        MockBackend().speak("   ", mood="warm")
        raise AssertionError("blank text should fail")
    except EngineError:
        pass


def test_server_refuses_a_backend_that_claims_amd_verification():
    try:
        require_unverified({"amd_verified": True, "capabilities": {}})
        raise AssertionError("claimed verification should be refused")
    except EngineError as exc:
        assert "amd_verified" in str(exc)


def test_http_mock_health_speak_chunk_and_barge_in():
    httpd = serve(MockBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(base + "/health", timeout=5) as resp:
            health = json.loads(resp.read().decode())
        assert health["backend"] == "mock"
        assert health["amd_verified"] is False
        assert health["capabilities"]["ltx_video"] is False

        body = json.dumps({"text": "hi", "mood": "soft"}).encode()
        req = Request(base + "/v1/live/speak", data=body, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as resp:
            spoken = json.loads(resp.read().decode())
        assert spoken["queued"] is True
        assert spoken["lip_sync"] is False

        with urlopen(base + "/v1/live/next_chunk", timeout=5) as resp:
            blob = resp.read()
            assert resp.headers["x-halolive-amd-verified"] == "0"
            assert resp.headers["x-halolive-lip-sync"] == "0"
        assert blob[:4] == b"SAL1"
        flags, _rgb, _pcm = unpack_sal1(blob)
        assert flags == 1

        barge = Request(
            base + "/v1/live/barge_in",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        # Queue another line, then drop it.
        urlopen(req, timeout=5).read()
        with urlopen(barge, timeout=5) as resp:
            dropped = json.loads(resp.read().decode())
        assert dropped["dropped_chunks"] >= 1

        empty = Request(
            base + "/v1/live/speak",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        try:
            urlopen(empty, timeout=5)
            raise AssertionError("empty speak should be HTTP 400")
        except HTTPError as exc:
            assert exc.code == 400
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_http_rocm_speak_is_501(monkeypatch):
    try:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    except ImportError:
        pass
    from halolive.engine import kokoro_voice

    monkeypatch.setattr(kokoro_voice, "_PIPELINE", None)
    httpd = serve(RocmBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        req = Request(
            f"http://127.0.0.1:{port}/v1/live/speak",
            data=b'{"text":"hi","mood":"warm"}',
            headers={"Content-Type": "application/json"},
        )
        try:
            urlopen(req, timeout=5)
            raise AssertionError("expected 501")
        except HTTPError as exc:
            assert exc.code == 501
            body = json.loads(exc.read().decode())
            assert body["amd_verified"] is False
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_http_sparklive_switch_direct_moods_and_chat_proxy(monkeypatch, tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen_requests: list[dict[str, object]] = []

    class StubMindHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            payload = json.loads(self.rfile.read(n).decode())
            seen_requests.append(payload)
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                chunks = [
                    {"choices": [{"delta": {"content": "Hello "}}]},
                    {"choices": [{"delta": {"content": "there."}}]},
                ]
                for item in chunks:
                    self.wfile.write(f"data: {json.dumps(item)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                out = json.dumps({"choices": [{"message": {"content": "Hello there."}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

    stub = ThreadingHTTPServer(("127.0.0.1", 0), StubMindHandler)
    stub_port = stub.server_address[1]
    stub_thread = threading.Thread(target=stub.serve_forever, daemon=True)
    stub_thread.start()

    monkeypatch.setenv("HALOLIVE_ENTITIES_DIR", str(tmp_path / "entities"))
    monkeypatch.setenv("HALOLIVE_MIND_URL", f"http://127.0.0.1:{stub_port}/v1")
    monkeypatch.setenv("HALOLIVE_MIND_MODEL", "stub-qwen")

    try:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    except ImportError:
        pass
    from halolive.engine import kokoro_voice

    monkeypatch.setattr(kokoro_voice, "_PIPELINE", None)

    rocm_health = RocmBackend().health()
    assert rocm_health["available_entities"] == ["default"]
    assert rocm_health["capabilities"]["llm"] is True

    httpd = serve(MockBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(base + "/health", timeout=5) as resp:
            health = json.loads(resp.read().decode())
        assert health["available_entities"] == ["default"]
        assert health["amd_verified"] is False

        switch_req = Request(
            base + "/v1/live/switch",
            data=b'{"entity":"default"}',
            headers={"Content-Type": "application/json"},
        )
        with urlopen(switch_req, timeout=5) as resp:
            switched = json.loads(resp.read().decode())
        assert switched["ok"] is True
        assert switched["entity"] == "default"

        direct_req = Request(
            base + "/v1/live/direct",
            data=json.dumps({"mood": {"name": "smile", "intensity": 0.7}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(direct_req, timeout=5) as resp:
            directed = json.loads(resp.read().decode())
        assert directed["ok"] is True
        assert directed["mood"] == "warm"

        speak_req = Request(
            base + "/v1/live/speak",
            data=json.dumps({"text": "Testing alias", "mood": "think"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(speak_req, timeout=5) as resp:
            spoken = json.loads(resp.read().decode())
        assert spoken["mood"] == "thoughtful"

        chat_req = Request(
            base + "/v1/chat/completions",
            data=json.dumps(
                {"model": "default", "messages": [{"role": "user", "content": "Hi"}], "stream": True}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(chat_req, timeout=5) as resp:
            sse_raw = resp.read().decode()
        assert "Hello " in sse_raw
        assert "data: [DONE]" in sse_raw
        assert seen_requests[0]["model"] == "stub-qwen"
        assert seen_requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert "Current local date and time:" in seen_requests[0]["messages"][0]["content"]
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()
        stub.shutdown()
        stub_thread.join(timeout=5)
        stub.server_close()


def test_next_chunk_scene_gen_triggers_transition_only_on_speech_onset():
    backend = MockBackend()
    httpd = serve(backend, "127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        def _next():
            with urlopen(base + "/v1/live/next_chunk", timeout=5) as resp:
                return resp.headers["x-sparklive-scene-gen"], resp.headers["x-sparklive-transition-ms"]

        assert _next() == ("1", "0")
        backend.speak("One.", mood="warm")
        backend.speak("Two.", mood="warm")
        assert _next() == ("2", "100")
        assert _next() == ("2", "0")
        assert _next() == ("2", "0")
        backend.speak("Three.", mood="warm")
        assert _next() == ("3", "100")
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_http_play_pcm_queues_speech_chunk():
    import base64
    import struct

    backend = MockBackend()
    httpd = serve(backend, "127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 400 ms of 24 kHz mono PCM
        pcm = struct.pack("<" + "h" * 9600, *([1000] * 9600))
        req = Request(
            base + "/v1/live/play_pcm",
            data=json.dumps(
                {
                    "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                    "sample_rate": 24000,
                    "format": "s16le",
                    "mood": "smile",
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=5) as resp:
            out = json.loads(resp.read().decode())
        assert out["ok"] is True
        assert out["queued"] is True
        assert out["mood"] == "warm"
        assert out["amd_verified"] is False

        with urlopen(base + "/v1/live/next_chunk", timeout=5) as resp:
            assert resp.headers["x-sparklive-transition-ms"] == "100"
            blob = resp.read()
        flags, _rgb, _pcm = unpack_sal1(blob)
        assert flags == 1
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_clean_tts_text_strips_sparklive_stage_tags():
    from halolive.engine.kokoro_voice import clean_tts_text

    assert clean_tts_text("[excited] Glad to hear it!") == "Glad to hear it!"
    assert clean_tts_text("[playful] Ha, [laughs] fair enough.") == "Ha, fair enough."
    assert clean_tts_text("[sighs]") == ""
    assert clean_tts_text("# Heading\n- Powered by **AvatarForcing** and `Kokoro`!") == "Heading Powered by AvatarForcing and Kokoro!"


def test_parse_voice_blend_normalizes_weights():
    from halolive.engine.kokoro_voice import parse_voice_blend

    assert parse_voice_blend("am_onyx") == [("am_onyx", 1.0)]
    blend = parse_voice_blend("em_alex:0.55+am_onyx:0.45")
    assert len(blend) == 2
    assert blend[0][0] == "em_alex" and abs(blend[0][1] - 0.55) < 1e-6
    assert blend[1][0] == "am_onyx" and abs(blend[1][1] - 0.45) < 1e-6
    equal = parse_voice_blend("em_alex+am_onyx")
    assert equal == [("em_alex", 0.5), ("am_onyx", 0.5)]


def test_tts_router_selects_and_falls_back_cleanly(monkeypatch, tmp_path):
    import pytest

    from halolive.engine.interface import BackendNotReady
    from halolive.engine.tts import active_tts_backend

    assert active_tts_backend("kokoro") == "kokoro"
    assert active_tts_backend("chatterbox-turbo") == "chatterbox"
    assert active_tts_backend("qwen3-tts") == "qwen3"
    with pytest.raises(BackendNotReady):
        active_tts_backend("bogus-tts")

    monkeypatch.setenv("HALOLIVE_VOICE_REF", str(tmp_path / "missing.wav"))
    monkeypatch.setenv("HALOLIVE_TTS", "auto")
    assert active_tts_backend() == "kokoro"


def test_clean_for_tts_preserves_chatterbox_cues_only_for_chatterbox():
    from halolive.engine.server import _inject_runtime_context
    from halolive.engine.tts import clean_for_tts

    src = "[warm] Well, [chuckle] I checked **Gonzales** (smiles) and it is 52 degrees. [sigh]"
    assert clean_for_tts(src, backend="chatterbox") == "Well, [chuckle] I checked Gonzales and it is 52 degrees. [sigh]"
    assert clean_for_tts(src, backend="qwen3") == "Well, I checked Gonzales and it is 52 degrees."
    assert clean_for_tts(src, backend="kokoro") == "Well, I checked Gonzales and it is 52 degrees."
    assert clean_for_tts("[excited]! We hit 25 fps!", backend="kokoro") == "We hit 25 fps!"
    assert clean_for_tts("We hit 25 fps [excited]!", backend="kokoro") == "We hit 25 fps!"
    assert clean_for_tts("(excited) We hit 25 fps!", backend="kokoro") == "We hit 25 fps!"

    payload = {"messages": [{"role": "system", "content": "Base."}]}
    _inject_runtime_context(payload)
    assert "remember_fact" in payload["messages"][0]["content"]


def test_runtime_tts_switch_and_entities_discovery(tmp_path, monkeypatch):
    from halolive.engine.entities import list_entities, resolve_entity
    from halolive.engine.tts import active_tts_backend, set_active_tts_backend

    ent_dir = tmp_path / "entities"
    (ent_dir / "hal").mkdir(parents=True)
    (ent_dir / "hal" / "portrait.png").write_bytes(b"png")
    (ent_dir / "hal" / "voice_ref.wav").write_bytes(b"wav")
    (ent_dir / "empty").mkdir(parents=True)
    monkeypatch.setenv("HALOLIVE_ENTITIES_DIR", str(ent_dir))
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(tmp_path / "sparklive"))

    assert list_entities() == ["default", "hal"]
    hal = resolve_entity("hal")
    assert hal is not None and hal["portrait"].endswith("portrait.png")
    assert resolve_entity("missing") is None

    try:
        info = set_active_tts_backend("kokoro")
        assert info["backend"] == "kokoro"
        assert active_tts_backend() == "kokoro"
        info2 = set_active_tts_backend("chatterbox")
        assert info2["backend"] == "chatterbox"
        assert active_tts_backend() == "chatterbox"
    finally:
        set_active_tts_backend("auto")


def test_sync_entity_portraits_and_active_persona_context(tmp_path, monkeypatch):
    from PIL import Image

    from halolive.engine.entities import sync_entity_portraits_for_gateway
    from halolive.mind.memory import load_context_block, set_active_persona_path

    ent_dir = tmp_path / "entities"
    assets_dir = tmp_path / "sparklive"
    (ent_dir / "velvet").mkdir(parents=True)
    Image.new("RGB", (64, 48), (12, 34, 56)).save(ent_dir / "velvet" / "portrait.png")
    (ent_dir / "velvet" / "persona.md").write_text("Velvet persona active.", encoding="utf-8")

    (ent_dir / "broken").mkdir(parents=True)
    (ent_dir / "broken" / "portrait.png").write_bytes(b"not-an-image")

    monkeypatch.setenv("HALOLIVE_ENTITIES_DIR", str(ent_dir))
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(tmp_path / "sparklive"))
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(assets_dir))
    monkeypatch.setenv("HALOLIVE_AVATAR_IMAGE", "")

    synced = sync_entity_portraits_for_gateway(assets_dir)
    velvet_home = assets_dir / "avatars" / "velvet-avatar" / "identity" / "home.png"
    assert synced["velvet"] == str(velvet_home)
    assert velvet_home.is_file()
    with Image.open(velvet_home) as out:
        assert out.size == (512, 512)
    assert "broken" not in synced

    # Even if cached home.png is overwritten with tiny bytes and a newer mtime, sha256 mismatch repairs it.
    velvet_home.write_bytes(b"tiny")
    synced_repaired = sync_entity_portraits_for_gateway(assets_dir)
    assert synced_repaired["velvet"] == str(velvet_home)
    assert velvet_home.stat().st_size > 1000

    base_persona = tmp_path / "user_persona.md"
    base_persona.write_text("User is Ian in Gonzales.", encoding="utf-8")
    monkeypatch.setenv("HALOLIVE_PERSONA_PATH", str(base_persona))

    try:
        set_active_persona_path(str(ent_dir / "velvet" / "persona.md"))
        ctx = load_context_block()
        assert "User is Ian in Gonzales." in ctx
        assert "Velvet persona active." in ctx
        assert "Active avatar persona" in ctx
    finally:
        set_active_persona_path(None)


def test_http_rocm_motion_routes_and_entity_switch(tmp_path, monkeypatch):
    from PIL import Image

    from halolive.engine.tts import set_voice_ref_override
    from halolive.mind.memory import set_active_persona_path

    ent_dir = tmp_path / "entities"
    clips_dir = tmp_path / "clips"
    model_dir = tmp_path / "ltx-video"
    assets_dir = tmp_path / "sparklive"
    (ent_dir / "velvet").mkdir(parents=True)
    Image.new("RGB", (64, 64), (40, 80, 120)).save(ent_dir / "velvet" / "portrait.png")
    (ent_dir / "velvet" / "voice_ref.wav").write_bytes(b"RIFF")
    (ent_dir / "velvet" / "persona.md").write_text("Velvet HTTP persona.", encoding="utf-8")
    (clips_dir / "velvet").mkdir(parents=True)
    (clips_dir / "velvet" / "warm_smile.mp4").write_bytes(b"\x00" * 2048)

    monkeypatch.setenv("HALOLIVE_ENTITIES_DIR", str(ent_dir))
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(tmp_path / "sparklive"))
    monkeypatch.setenv("HALOLIVE_MOTION_CLIPS_DIR", str(clips_dir))
    monkeypatch.setenv("HALOLIVE_MOTION_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(assets_dir))

    httpd = serve(RocmBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/v1/live/ltx_prompts", timeout=5) as resp:
            prompts = json.loads(resp.read().decode())
        assert prompts["ok"] is True
        assert "warm_smile" in prompts["prompts"]

        req_enc = Request(
            f"http://127.0.0.1:{port}/v1/live/encode_prompt",
            data=json.dumps({"prompt": "Slow thoughtful head tilt"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req_enc, timeout=5) as resp:
            enc = json.loads(resp.read().decode())
        assert enc["ok"] is True

        req_sw = Request(
            f"http://127.0.0.1:{port}/v1/live/switch",
            data=json.dumps({"entity": "velvet"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req_sw, timeout=5) as resp:
            sw = json.loads(resp.read().decode())
        assert sw["ok"] is True and sw["entity"] == "velvet"
        assert sw["voice_ref"].endswith("velvet/voice_ref.wav")

        with urlopen(f"http://127.0.0.1:{port}/v1/live/motion_clips", timeout=5) as resp:
            clips = json.loads(resp.read().decode())
        assert clips["entity"] == "velvet"
        assert [c["id"] for c in clips["standard"]] == ["warm_smile"]

        req_def = Request(
            f"http://127.0.0.1:{port}/v1/live/switch",
            data=json.dumps({"entity": "default"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req_def, timeout=5) as resp:
            sw_def = json.loads(resp.read().decode())
        assert sw_def["entity"] == "default"

        req_mood = Request(
            f"http://127.0.0.1:{port}/v1/live/direct",
            data=json.dumps({"mood": "curious", "source": "avatar-studio"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req_mood, timeout=5) as resp:
            mres = json.loads(resp.read().decode())
        assert mres["ok"] is True and mres["mood"] == "curious"
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            hlth = json.loads(resp.read().decode())
        assert hlth["mood"] == "curious"
    finally:
        set_voice_ref_override(None)
        set_active_persona_path(None)
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_split_first_clause_and_extract_gesture_cue():
    from halolive.engine.tts import clean_for_tts, extract_gesture_cue, split_first_clause

    text = "I just checked the latest build logs on strix one, and every single GPU motion test finished cleanly."
    clauses = split_first_clause(text)
    assert len(clauses) == 2
    assert clauses[0].endswith(",")
    assert " ".join(clauses) == text
    assert split_first_clause("Short greeting.") == ["Short greeting."]

    assert extract_gesture_cue("[warm] [smile] Great to see you!") == "smile"
    assert extract_gesture_cue("That is hilarious [chuckle] honestly.") == "laugh"
    assert extract_gesture_cue("(nods) Makes total sense.") == "nod"
    assert extract_gesture_cue("Plain spoken sentence.") is None
    assert clean_for_tts("[chuckles] Hi! [laughs]", backend="chatterbox") == "[chuckle] Hi! [laugh]"


def test_mood_persistence_context_and_kokoro_voice_override(tmp_path, monkeypatch):
    from PIL import Image

    from halolive.engine.entities import resolve_entity
    from halolive.engine.tts import default_kokoro_voice, set_kokoro_voice_override
    from halolive.mind.memory import load_context_block, set_active_mood

    ent_dir = tmp_path / "entities"
    (ent_dir / "amanda").mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 40, 50)).save(ent_dir / "amanda" / "portrait.png")
    (ent_dir / "amanda" / "kokoro_voice.txt").write_text("af_heart:0.65+af_bella:0.35\n", encoding="utf-8")
    monkeypatch.setenv("HALOLIVE_ENTITIES_DIR", str(ent_dir))
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(tmp_path / "sparklive"))

    info = resolve_entity("amanda")
    assert info is not None and info["kokoro_voice"] == "af_heart:0.65+af_bella:0.35"

    backend = RocmBackend()
    try:
        res_sw = backend.switch_entity("amanda")
        assert res_sw is not None and res_sw["kokoro_voice"] == "af_heart:0.65+af_bella:0.35"
        assert default_kokoro_voice() == "af_heart:0.65+af_bella:0.35"

        backend.set_mood("curious", trigger_clip=False)
        assert backend.health()["mood"] == "curious"
        assert "Current mood: curious." in load_context_block()
        assert backend._mood_pinned is True
        # Speak with default 'warm' preserves pinned 'curious' mood rather than resetting.
        from halolive.engine import kokoro_voice
        from halolive.engine.interface import MediaChunk

        monkeypatch.setattr(backend, "_active_video_worker", lambda: None)
        monkeypatch.setattr(
            kokoro_voice,
            "synthesize",
            lambda txt, *, mood="warm": [
                MediaChunk(
                    sal1=pack_sal1([solid_frame((0, 0, 0))], b"\x00" * (SAMPLES_PER_FRAME * 2), speech=True),
                    speech=True,
                    lip_sync=False,
                    backend="rocm",
                    amd_verified=False,
                    note="stub",
                    n_frames=1,
                )
            ],
        )
        sp_res = backend.speak("Testing [pause 1s] one two.", mood="warm")
        assert sp_res["mood"] == "curious"
        assert sp_res["spoken_text"] == "Testing one two."
        assert sp_res["duration_ms"] >= 600
        h_sp = backend.health()
        assert h_sp["mood"] == "curious"
        assert h_sp["last_spoken"]["text"] == "Testing one two."
        assert h_sp["last_spoken"]["duration_ms"] >= 600
        backend.barge_in()
        assert backend.health()["last_spoken"] is None
        backend.set_mood("warm", trigger_clip=False)
        assert "Current mood:" not in load_context_block()

        h_now = backend.health()
        st = h_now.get("stack")
        assert isinstance(st, dict)
        for key in ("host", "face", "voice", "ears", "mind", "memory", "motion", "camera", "mic", "tools", "mcp"):
            assert key in st and st[key]
        from halolive.mind.tools import TOOL_SCHEMAS

        assert h_now["tools"]["builtin"] == len(TOOL_SCHEMAS)
        assert h_now["tools"]["total"] >= len(TOOL_SCHEMAS)
        assert h_now.get("hostname")
        assert isinstance(h_now.get("latency"), dict)
        mock_st = MockBackend().health().get("stack")
        assert isinstance(mock_st, dict) and "mock" in mock_st["host"]
        assert "mcp" in mock_st

        from halolive.engine.tts import split_pause_segments, synthesize_pcm
        from halolive.engine import kokoro_voice
        import numpy as np

        assert split_pause_segments("alpha [pause 2s] omega") == [("alpha", 2.0), ("omega", 0.0)]
        assert split_pause_segments("alpha (pause) omega") == [("alpha", 2.0), ("omega", 0.0)]

        spoken_parts: list[str] = []

        def _fake_ko(txt: str):
            spoken_parts.append(txt)
            return b"\x10\x00" * 4410, np.ones(1600, dtype=np.float32) * 0.25

        monkeypatch.setattr(kokoro_voice, "synthesize_pcm", _fake_ko)
        pcm44, pcm16 = synthesize_pcm("Alpha [pause 2s] omega.", backend="kokoro")
        assert spoken_parts == ["Alpha", "omega."]
        assert len(pcm44) == (4410 + 88200 + 4410) * 2
        assert abs((len(pcm16) / 16000.0) - 2.2) < 0.02

        from halolive.engine.tts import split_first_clause, active_tts_backend, set_active_tts_backend

        parts_comma = split_first_clause("Checking the studio lighting, everything looks smoother now.")
        assert len(parts_comma) == 2 and parts_comma[0] == "Checking the studio lighting,"
        parts_dot = split_first_clause("First short check is ready. Now let us test the full sentence streaming path.")
        assert len(parts_dot) == 2 and parts_dot[0] == "First short check is ready."

        (ent_dir / "amanda" / "tts.txt").write_text("chatterbox\n", encoding="utf-8")
        info_tts = resolve_entity("amanda")
        assert info_tts is not None and info_tts["tts"] == "chatterbox"
        monkeypatch.setenv("HALOLIVE_TTS", "kokoro")
        backend._tts_manual_override = False
        res_ent = backend.switch_entity("amanda")
        assert res_ent is not None and res_ent["tts"] == "chatterbox"
        assert active_tts_backend() == "chatterbox"
        # Switching back to default without manual override restores env default
        backend.switch_entity("default")
        assert active_tts_backend() == "kokoro"
        # Explicit set_tts pins manual override across switch_entity
        backend.set_tts("kokoro")
        backend.switch_entity("amanda")
        assert active_tts_backend() == "kokoro"
    finally:
        set_active_tts_backend("auto")
        set_kokoro_voice_override(None)
        set_active_mood("warm")


def test_pause_splice_trims_trailing_and_leading_tts_silence(monkeypatch):
    import numpy as np
    from halolive.engine import kokoro_voice
    from halolive.engine.tts import synthesize_pcm

    def _padded_ko(txt: str):
        # 250 ms leading silence + 200 ms tone + 300 ms trailing silence (0.75 s total)
        lead16 = np.zeros(int(0.25 * 16000), dtype=np.float32)
        tone16 = np.ones(int(0.20 * 16000), dtype=np.float32) * 0.25
        tail16 = np.zeros(int(0.30 * 16000), dtype=np.float32)
        arr16 = np.concatenate([lead16, tone16, tail16])
        arr44 = np.zeros(int(0.75 * 44100), dtype="<i2")
        s0 = int(0.25 * 44100)
        s1 = int(0.45 * 44100)
        arr44[s0:s1] = 2000
        return arr44.tobytes(), arr16

    monkeypatch.setattr(kokoro_voice, "synthesize_pcm", _padded_ko)

    # Single segment without [pause] stays untouched
    pcm44_single, pcm16_single = synthesize_pcm("Alpha.", backend="kokoro")
    assert abs((len(pcm16_single) / 16000.0) - 0.75) < 0.01
    assert abs((len(pcm44_single) / 2.0 / 44100.0) - 0.75) < 0.01

    # Pause splice trims trailing silence before gap and leading silence after gap (~2.07 s gap)
    pcm44, pcm16 = synthesize_pcm("Alpha [pause 2s] omega.", backend="kokoro")
    active = np.where(np.abs(pcm16) > 0.05)[0]
    gap_s = (int(active[np.argmax(np.diff(active)) + 1]) - int(active[np.argmax(np.diff(active))])) / 16000.0
    assert 1.95 <= gap_s <= 2.20
    assert len(pcm44) > 0


def test_detect_closure_frames_silence_and_preplosive():
    import numpy as np
    from halolive.video.avatarforcing import detect_closure_frames

    spf = 640
    # 5 vowel frames (0..4), 1 pre-plosive closure frame (5) before burst (6..7), 2 silent pause frames (8..9)
    frames = []
    for idx in range(10):
        if idx in (8, 9):
            frames.append(np.zeros(spf, dtype=np.float32))
        elif idx == 5:
            frames.append(np.ones(spf, dtype=np.float32) * 0.008)
        else:
            frames.append(np.ones(spf, dtype=np.float32) * 0.5)
    pcm = np.concatenate(frames)
    w = detect_closure_frames(pcm, fps=25, sample_rate=16000)
    assert w.shape == (10,)
    assert np.all(w[:5] == 0.0)
    assert abs(float(w[5]) - 0.75) < 1e-6
    assert w[6] == 0.0 and w[7] == 0.0
    assert w[8] == 1.0 and w[9] == 1.0


def test_portrait_gen_and_voice_ref_endpoints(tmp_path, monkeypatch):
    import base64
    import json
    import struct
    import threading
    import urllib.error
    import urllib.request
    from halolive.engine.backends import MockBackend
    from halolive.engine.server import serve
    from halolive.engine.tts import set_voice_ref_override
    from halolive.video import portrait_gen

    model_dir = tmp_path / "z-image-turbo"
    model_dir.mkdir(parents=True)
    (model_dir / "model_index.json").write_text('{"_class_name":"ZImagePipeline"}', encoding="utf-8")
    monkeypatch.setenv("HALOLIVE_IMAGE_GEN_MODEL", str(model_dir))
    monkeypatch.setenv("HALOLIVE_IMAGE_GEN", "1")
    assert portrait_gen.portrait_gen_available() is True

    monkeypatch.setenv("HALOLIVE_IMAGE_GEN", "0")
    assert portrait_gen.portrait_gen_available() is False
    monkeypatch.setenv("HALOLIVE_IMAGE_GEN", "1")

    monkeypatch.setattr(
        portrait_gen,
        "generate_portrait_png",
        lambda prompt, size="768x768", steps=None, seed=0: (b"\x89PNG\r\n\x1a\nFAKEPNG", {"seed": 7, "model": "z-image-turbo", "pipeline": "ZImagePipeline", "elapsed_s": 1.2}),
    )

    ent_dir = tmp_path / "entities"
    ent_dir.mkdir()
    monkeypatch.setenv("HALOLIVE_ENTITIES_DIR", str(ent_dir))

    # Minimal valid RIFF/WAVE header + 100 zero samples
    pcm = b"\x00\x00" * 100
    wav_hdr = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data", len(pcm))
    valid_wav = wav_hdr + pcm

    httpd = serve(MockBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        req = urllib.request.Request(
            f"{base}/v1/images/generations",
            data=json.dumps({"prompt": "studio portrait", "size": "768x768", "steps": 8}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            ig = json.loads(r.read().decode())
        assert ig["ok"] is True and ig["amd_verified"] is False
        assert base64.b64decode(ig["data"][0]["b64_json"]) == b"\x89PNG\r\n\x1a\nFAKEPNG"

        req_vr = urllib.request.Request(
            f"{base}/v1/live/voice_ref",
            data=json.dumps({"entity": "custom_test", "wav_b64": base64.b64encode(valid_wav).decode(), "ref_text": "Hello studio."}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_vr, timeout=5) as r:
            vr = json.loads(r.read().decode())
        assert vr["ok"] is True and vr["amd_verified"] is False
        assert (ent_dir / "custom_test" / "voice_ref.wav").is_file()
        assert (ent_dir / "custom_test" / "voice_ref.txt").read_text(encoding="utf-8").strip() == "Hello studio."

        req_bad = urllib.request.Request(
            f"{base}/v1/live/voice_ref",
            data=json.dumps({"entity": "custom_test", "wav_b64": base64.b64encode(b"NOT_A_WAV" * 10).decode()}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_bad, timeout=5)
            assert False, "expected HTTPError for non-WAV payload"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        set_voice_ref_override(None)
        httpd.shutdown()
        httpd.server_close()



