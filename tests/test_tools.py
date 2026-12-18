# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for persistent memory, read-only project guardrails, tool agent, and smart vision."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from halolive.gateway_launcher import _should_attach_camera
from halolive.mind.agent import stream_chat_with_tools
from halolive.mind.memory import (
    forget_fact,
    load_context_block,
    load_memory,
    recall_memory,
    remember_fact,
)
from halolive.mind.tools import list_projects, read_project_file, search_projects


def test_memory_remember_recall_forget_and_context_block(tmp_path):
    mem_path = tmp_path / "memory.json"
    persona_path = tmp_path / "persona.md"
    persona_path.write_text("- User: Ian\n- Home location: Gonzales, LA 70737\n", encoding="utf-8")

    res = remember_fact("favorite_coffee", "dark roast", path=mem_path)
    assert res["ok"] is True
    assert res["total"] == 1

    # Case-insensitive update preserves single entry
    res2 = remember_fact("Favorite_Coffee", "espresso", path=mem_path)
    assert res2["ok"] is True
    assert load_memory(path=mem_path) == {"Favorite_Coffee": "espresso"}

    remember_fact("city", "Gonzales, LA", path=mem_path)
    recalled = recall_memory("", path=mem_path)
    assert recalled["count"] == 2

    ctx = load_context_block(memory_path=mem_path, persona_path=persona_path)
    assert "User profile:" in ctx
    assert "Gonzales, LA 70737" in ctx
    assert "Saved facts:" in ctx
    assert "espresso" in ctx

    removed = forget_fact("favorite_coffee", path=mem_path)
    assert removed == {"ok": True, "removed": True, "key": "Favorite_Coffee"}
    assert load_memory(path=mem_path) == {"city": "Gonzales, LA"}


def test_projects_tools_enforce_readonly_containment_and_block_secrets(tmp_path):
    root = tmp_path / "projects"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    secret_out = outside / "outside.txt"
    secret_out.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")

    demo = root / "demo"
    demo.mkdir()
    (demo / "README.md").write_text("Halo Live runs on AMD Strix Halo.\n", encoding="utf-8")
    (demo / "secret_key.pem").write_text("PRIVATE_KEY_DATA", encoding="utf-8")
    (root / ".env").write_text("API_KEY=should_not_leak", encoding="utf-8")

    tax_dir = root / "2025-tax-prep"
    tax_dir.mkdir()
    (tax_dir / "w2.txt").write_text("TAX_DOC_CONFIDENTIAL", encoding="utf-8")

    link_out = root / "escape"
    link_out.symlink_to(outside)

    listed = list_projects("", root=root)
    assert listed["ok"] is True
    names = {e["name"] for e in listed["entries"]}
    assert "demo" in names
    assert ".env" not in names
    assert "2025-tax-prep" not in names
    assert "escape" not in names

    # Allowed file works
    ok_read = read_project_file("demo/README.md", root=root)
    assert ok_read["ok"] is True
    assert "Strix Halo" in ok_read["content"]

    ok_search = search_projects("Strix Halo", root=root)
    assert ok_search["ok"] is True
    assert len(ok_search["hits"]) == 1
    assert ok_search["hits"][0]["path"] == "demo/README.md"

    # Sensitive, tax, dotfile, traversal, and escaping symlink reads are all denied
    for blocked in (".env", "demo/secret_key.pem", "2025-tax-prep/w2.txt", "../outside/outside.txt", "escape/outside.txt"):
        r = read_project_file(blocked, root=root)
        assert r["ok"] is False, f"expected denial for {blocked}"

    # Searches never leak denied contents
    for hidden_term in ("should_not_leak", "PRIVATE_KEY_DATA", "TAX_DOC_CONFIDENTIAL", "TOP_SECRET_OUTSIDE"):
        s = search_projects(hidden_term, root=root)
        assert s["ok"] is True
        assert s["hits"] == []


def test_stream_chat_with_tools_direct_passthrough_and_tool_roundtrip():
    recorded_payloads: list[dict] = []
    mode = {"scenario": "direct"}

    class _StubLLMHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode())
            recorded_payloads.append(body)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            if mode["scenario"] == "direct" or len(recorded_payloads) > 1:
                words = ["Hello ", "Ian!"] if mode["scenario"] == "direct" else ["It is ", "72 degrees."]
                for w in words:
                    chunk = {"choices": [{"index": 0, "delta": {"content": w}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                # Round 1: pre-tool delta (empty in 'tool' mode, filler text in 'prefill_tool') + split tool_calls
                filler = "Let me check." if mode["scenario"] == "prefill_tool" else ""
                chunks = [
                    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": filler}}]},
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "get_weather", "arguments": '{"loca'},
                                        }
                                    ]
                                },
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"arguments": 'tion":"Gonzales, LA"}'},
                                        }
                                    ]
                                },
                            }
                        ]
                    },
                ]
                for item in chunks:
                    self.wfile.write(f"data: {json.dumps(item)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubLLMHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
    try:
        # Scenario A: direct content pass-through (1 upstream call only)
        recorded_payloads.clear()
        mode["scenario"] = "direct"
        out_a = b"".join(
            stream_chat_with_tools(
                endpoint,
                {"Content-Type": "application/json"},
                {"model": "stub", "messages": [{"role": "user", "content": "Hi"}]},
            )
        ).decode()
        assert len(recorded_payloads) == 1
        assert "Hello " in out_a and "Ian!" in out_a and "data: [DONE]" in out_a

        # Scenario B: tool_call -> execute -> final spoken SSE stream
        recorded_payloads.clear()
        mode["scenario"] = "tool"
        seen_calls: list[tuple[str, str | dict]] = []

        def _fake_exec(name: str, args: str | dict) -> str:
            seen_calls.append((name, args))
            return json.dumps({"ok": True, "temp_f": 72})

        out_b = b"".join(
            stream_chat_with_tools(
                endpoint,
                {"Content-Type": "application/json"},
                {"model": "stub", "messages": [{"role": "user", "content": "Weather?"}]},
                executor=_fake_exec,
            )
        ).decode()
        assert len(recorded_payloads) == 2
        assert seen_calls == [("get_weather", '{"location":"Gonzales, LA"}')]
        assert recorded_payloads[1]["messages"][-1]["role"] == "tool"
        assert "Let me check the weather for you." in out_b
        assert "72 degrees." in out_b

        # Scenario C: pre-tool filler text BEFORE tool_calls in Round 1 still executes tool!
        recorded_payloads.clear()
        seen_calls.clear()
        mode["scenario"] = "prefill_tool"
        out_c = b"".join(
            stream_chat_with_tools(
                endpoint,
                {"Content-Type": "application/json"},
                {"model": "stub", "messages": [{"role": "user", "content": "Weather?"}]},
                executor=_fake_exec,
            )
        ).decode()
        assert len(recorded_payloads) == 2
        assert seen_calls == [("get_weather", '{"location":"Gonzales, LA"}')]
        assert recorded_payloads[1]["messages"][1]["content"] == "Let me check."
        assert "Let me check." in out_c and "72 degrees." in out_c
    finally:
        srv.shutdown()
        t.join(timeout=5)
        srv.server_close()


def test_smart_vision_query_detection():
    assert _should_attach_camera("What am I holding right now?", "smart") is True
    assert _should_attach_camera("What color and shape am I holding up?", "smart") is True
    assert _should_attach_camera("Hold up a second—can you see what I have?", "smart") is True
    assert _should_attach_camera("Can you see behind me?", "smart") is True
    assert _should_attach_camera("What color is my shirt?", "smart") is True
    assert _should_attach_camera("What is 2 plus 2?", "smart") is False
    assert _should_attach_camera("Look at these gestures. Take a look.", "smart") is False
    assert _should_attach_camera("What is two plus two?", "smart") is False
    assert _should_attach_camera("What is two plus two?", "always") is True
    assert _should_attach_camera("What am I holding?", "off") is False


def test_eval_seedbank_shuffle_preserves_memory_dependency():
    from halolive.eval_seedbank import ordered_questions

    qs = ordered_questions(seed=42, limit=20)
    assert len(qs) == 20
    qids = [q.qid for q in qs]
    assert len(set(qids)) == 20
    i15 = qids.index(15)
    assert qids[i15 + 1] == 16


def test_slow_tool_ack_skips_fast_memory_tools():
    from halolive.mind.agent import _slow_tool_ack

    assert "weather" in _slow_tool_ack([{"function": {"name": "get_weather"}}]).lower()
    assert "look that up" in _slow_tool_ack([{"function": {"name": "web_search"}}]).lower()
    assert "link" in _slow_tool_ack([{"function": {"name": "fetch_url"}}]).lower()
    assert _slow_tool_ack([{"function": {"name": "remember_fact"}}]) == ""
    assert _slow_tool_ack([{"function": {"name": "recall_memory"}}]) == ""


def test_rebrand_index_html_to_strixlive_preserves_client():
    from halolive.gateway_launcher import rebrand_index_html

    sample = (
        "<title>SparkLive</title>\n"
        "</svg>\n    SparkLive\n  </button>\n"
        'import { SparkLiveClient } from "/sdk/web/spark-live.js";\n'
        '"SparkLive is waiting for Glitter to come up on this box."\n'
        '"SparkLive performs what it says and does."\n'
        '"in a SparkLive folder."\n'
    )
    out = rebrand_index_html(sample)
    assert "<title>StrixLive</title>" in out
    assert "</svg>\n    StrixLive\n" in out
    assert "StrixLive is waiting for the engine to come up on this box." in out
    assert "StrixLive performs what it says and does." in out
    assert "in a StrixLive folder." in out
    assert 'SparkLiveClient' in out
    assert '/sdk/web/spark-live.js' in out


def test_rebrand_index_html_injects_pip_move_and_resize_controls():
    from halolive.gateway_launcher import rebrand_index_html

    sample = (
        "<html><head><title>SparkLive</title><style>#pip{width:124px;}</style></head>"
        '<body><div id="pip" hidden><video id="selfCam"></video></div></body></html>'
    )
    out = rebrand_index_html(sample)
    assert "#pip.pip-custom" in out
    assert "#pip-resize" in out
    assert "strixlive.pip.v1" in out
    assert "pipLocalCam" in out
    assert "/v1/local/camera/status" in out
    assert "/v1/local/camera.mjpg" in out
    assert "/v1/local/av/sources" in out
    assert "strix-stack-wrap" in out
    assert "strix-cam-select" in out
    assert "strix-mic-select" in out
    assert "strix-vision-select" in out
    assert "strix-mirror-select" in out
    assert "pip-mirrored" in out
    assert "pip-unmirrored" in out
    assert "strixTelemetryPill" in out
    assert "setInterval(pollLocalFrame" not in out
    assert '<div id="pip" hidden>' in out
    assert out.index("#pip-resize") < out.index("</style>")
    assert out.index("strixlive.pip.v1") < out.index("</body>")


def test_fetch_url_blocks_private_and_local_targets():
    from halolive.mind.tools import fetch_url

    for bad in (
        "file:///etc/passwd",
        "http://localhost:8790/health",
        "http://127.0.0.1:18102/v1/models",
        "http://192.168.1.1/",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
    ):
        res = fetch_url(bad)
        assert res["ok"] is False, f"expected block for {bad}, got {res}"


def test_local_av_feeder_config_and_clean_stop():
    from halolive.local_av import LocalCameraFeeder, LocalMicFeeder

    cam = LocalCameraFeeder(device="/dev/video99", interval_s=0.1)
    assert cam.interval_s == 0.25
    assert cam.latest_jpeg() is None
    assert cam.v4l2_options() == {
        "input_format": "mjpeg",
        "video_size": "640x480",
        "framerate": "30",
    }
    sample_jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF\xff\xc4\x00\x1f\x00\xff\xd9"
    assert cam._extract_complete_jpeg(b"\x00\x01" + sample_jpg + b"\x00") == sample_jpg
    assert cam._extract_complete_jpeg(b"\xff\xd8\xff\xe0no-dht\xff\xd9") is None
    cam._publish_jpeg(sample_jpg)
    assert cam.frame_seq == 1
    assert cam.latest_jpeg() == sample_jpg
    assert cam.wait_next_jpeg(0, timeout=0.5) == (1, sample_jpg)
    cam.stop()
    assert cam.is_stopped() is True
    assert cam.wait_next_jpeg(1, timeout=0.5) == (1, None)

    mic = LocalMicFeeder(device="plughw:2,0", chunk_bytes=3200)
    cmd = mic.arecord_cmd()
    assert cmd[:4] == ["arecord", "-q", "-D", "plughw:2,0"]
    assert "S16_LE" in cmd and "16000" in cmd
    mic.stop()


def test_local_av_discovery_parsers_and_manager_routing():
    from halolive.local_av import LocalAVManager, _is_video_capture_info, parse_arecord_l

    assert _is_video_capture_info("Device Caps : 0x04200001\n\tVideo Capture\nMedia Driver Info")
    assert not _is_video_capture_info("Capabilities : Video Capture\nDevice Caps : 0x04a00000\n\tMetadata Capture\n")

    arecord_sample = (
        "**** List of CAPTURE Hardware Devices ****\n"
        "card 1: Generic_1 [HD-Audio Generic], device 0: SN6186 Analog [SN6186 Analog]\n"
        "card 2: Webcam [C922 Pro Stream Webcam], device 0: USB Audio [USB Audio]\n"
    )
    mics = parse_arecord_l(arecord_sample)
    assert [m["id"] for m in mics] == ["plughw:1,0", "plughw:2,0"]
    assert "C922 Pro Stream Webcam" in mics[1]["label"]

    seen_frames: list[str] = []

    class _FakeBridge:
        async def ingest_camera_frame(self, b64: str) -> None:
            seen_frames.append(b64)

        async def ingest_mic_pcm16k(self, pcm: bytes) -> None:
            pass

    import asyncio

    loop = asyncio.new_event_loop()
    try:
        mgr = LocalAVManager(
            _FakeBridge(),
            loop,
            camera_discover=lambda: [{"id": "/dev/video0", "name": "C922", "label": "C922 (/dev/video0)"}],
            mic_discover=lambda: mics,
        )
        st = mgr.select(camera="/dev/video0", vision_source="auto", start_feeders=False)
        assert st["active_camera"] == "/dev/video0"
        assert st["active_camera_label"] == "C922 (/dev/video0)"
        mgr._send_host_frame("f1")
        loop.run_until_complete(asyncio.sleep(0))
        assert seen_frames == ["f1"]

        # Switching browser cam active under auto suppresses host vision frames
        mgr.select(browser_cam_active=True, start_feeders=False)
        mgr._send_host_frame("f2")
        loop.run_until_complete(asyncio.sleep(0))
        assert seen_frames == ["f1"]

        # Explicitly forcing host vision delivers frames even with browser cam open
        mgr.select(vision_source="host", start_feeders=False)
        mgr._send_host_frame("f3")
        loop.run_until_complete(asyncio.sleep(0))
        assert seen_frames == ["f1", "f3"]
        mgr.stop()
    finally:
        loop.close()


def test_projects_fts5_index_and_search_integration(tmp_path, monkeypatch):
    from halolive.mind.projects_index import build_or_refresh_index, index_ready, search_fts
    from halolive.mind.tools import search_projects

    proj_root = tmp_path / "projects"
    (proj_root / "alpha").mkdir(parents=True)
    (proj_root / "alpha" / "README.md").write_text("Alpha telemetry bridge for Strix Halo.\n", encoding="utf-8")
    (proj_root / "secrets").mkdir(parents=True)
    (proj_root / "secrets" / "keys.md").write_text("secret token should never be indexed\n", encoding="utf-8")
    db_path = tmp_path / "idx.sqlite"

    monkeypatch.setenv("HALOLIVE_PROJECTS_DIR", str(proj_root))
    monkeypatch.setenv("HALOLIVE_PROJECTS_INDEX_PATH", str(db_path))

    res = build_or_refresh_index()
    assert res["ok"] is True
    assert res["added"] == 1
    assert index_ready() is True

    hits = search_fts("Strix Halo")
    assert hits and hits[0]["path"] == "alpha/README.md"
    assert search_fts("secret token") == []

    tool_res = search_projects("telemetry bridge")
    assert tool_res["ok"] is True
    assert tool_res["source"] == "fts5"
    assert tool_res["hits"][0]["path"] == "alpha/README.md"

    # Per-project file cap prevents one noisy repo from starving later alphabetical repos.
    (proj_root / "aaa-noisy").mkdir(parents=True)
    for i in range(6):
        (proj_root / "aaa-noisy" / f"doc_{i}.md").write_text("noise entry\n", encoding="utf-8")
    (proj_root / "zzz-target").mkdir(parents=True)
    (proj_root / "zzz-target" / "README.md").write_text("Unique StrixLive lantern note.\n", encoding="utf-8")
    res2 = build_or_refresh_index(max_files=10, max_files_per_project=2)
    assert res2["ok"] is True
    assert search_fts("lantern")[0]["path"] == "zzz-target/README.md"

    # README.md should outrank RESEARCH.md for equal keyword hits inside a repo
    (proj_root / "alpha" / "RESEARCH.md").write_text("Historical video model exploration: SoulX-FlashHead.\n", encoding="utf-8")
    (proj_root / "alpha" / "README.md").write_text("Active video model: AvatarForcing video model.\n", encoding="utf-8")
    build_or_refresh_index(max_files=20, max_files_per_project=10)
    ranked = search_fts("video model", project="alpha")
    assert ranked and ranked[0]["path"] == "alpha/README.md"

    from halolive.mind.tools import execute_tool, record_turn_latency

    record_turn_latency(112.0)
    record_turn_latency(140.0)
    lat_res = json.loads(execute_tool("get_latency_history", {"limit": 2}))
    assert lat_res["ok"] is True
    assert lat_res["measurements_ms"][-2:] == [112.0, 140.0]


def test_conservative_auto_memory_extraction_and_guards(tmp_path):
    from halolive.mind.memory import extract_durable_facts_from_turn, load_memory, maybe_auto_remember_turn

    # Must ignore fictional / benchmark / test prompts and questions
    assert extract_durable_facts_from_turn("My test project is named Marble Harbor. Can you give me a tagline?") == []
    assert extract_durable_facts_from_turn("In this story my name is Bob.") == []
    assert extract_durable_facts_from_turn("Is my favorite coffee espresso?") == []

    facts = extract_durable_facts_from_turn("My dog is named Max? Wait, my dog is Max. I live in Gonzales, LA.")
    assert ("dog_name", "Max") in facts
    assert ("home_location", "Gonzales, LA") in facts

    multi_fav = extract_durable_facts_from_turn("Remember that my favorite post-ride snack is beef jerky.")
    assert ("favorite_post_ride_snack", "beef jerky") in multi_fav

    mem_file = tmp_path / "mem.json"
    saved = maybe_auto_remember_turn("My favorite coffee is dark roast.", path=mem_file)
    assert ("favorite_coffee", "dark roast") in saved
    assert load_memory(mem_file)["favorite_coffee"] == "dark roast"


def test_avatar_self_control_lab_status_and_timers(monkeypatch):
    from halolive.engine.backends import MockBackend
    from halolive.mind import tools as mind_tools

    class _RichMock(MockBackend):
        def __init__(self):
            super().__init__()
            self.played: list[str] = []
            self.switched_to: list[str] = []

        def list_entities(self) -> list[str]:
            return ["default", "amanda"]

        def motion_clips(self, entity: str | None = None) -> dict[str, object]:
            return {"standard": [{"id": "smile", "ready": True}], "dynamic": {"clips": []}}

        def play_gesture(self, gesture: str) -> dict[str, object]:
            if gesture == "smile":
                self.played.append(gesture)
                return {"ok": True, "entity": self._entity, "gesture": gesture, "playing": True}
            raise RuntimeError(f"clip {gesture!r} missing")

        def switch_entity(self, entity: str) -> dict[str, object] | None:
            if entity in ("default", "amanda"):
                self._entity = entity
                self.switched_to.append(entity)
                return {"ok": True, "entity": entity}
            return None

    backend = _RichMock()
    mind_tools.register_runtime_backend(backend, engine_url="")
    mind_tools.clear_all_timers()
    try:
        ok_g = json.loads(mind_tools.execute_tool("play_gesture", {"gesture": "smile"}))
        assert ok_g["ok"] is True and ok_g["gesture"] == "smile"
        miss_g = json.loads(mind_tools.execute_tool("play_gesture", {"gesture": "backflip"}))
        assert miss_g["ok"] is False and miss_g["available"] is False
        assert "smile" in miss_g["available_clips"]

        mood_res = json.loads(mind_tools.execute_tool("set_mood", {"mood": "curious"}))
        assert mood_res["ok"] is True and backend.health()["mood"] == "curious"

        sw_ok = json.loads(mind_tools.execute_tool("switch_entity", {"entity": "amanda"}))
        assert sw_ok["ok"] is True and backend._entity == "amanda"
        sw_bad = json.loads(mind_tools.execute_tool("switch_entity", {"entity": "unknown_person"}))
        assert sw_bad["ok"] is False and "amanda" in sw_bad["available_entities"]

        # Host telemetry parsing (amdgpu_top JSON + rocm-smi fallback + invalid host guard)
        sample_amdgpu = json.dumps(
            {
                "ROCm version": "10.2.0",
                "devices": [
                    {
                        "Info": {"DeviceName": "Radeon 8060S Graphics", "ASIC Name": "GFX1151/Strix Halo"},
                        "gpu_activity": {"GFX": {"value": 12}},
                        "Sensors": {
                            "Edge Temperature": {"value": 47},
                            "CPU Tctl": {"value": 56},
                            "Average Power": {"value": 24},
                        },
                        "VRAM": {
                            "Total GTT": {"unit": "MiB", "value": 119234},
                            "Total GTT Usage": {"unit": "MiB", "value": 30720},
                            "Total VRAM": {"unit": "MiB", "value": 1024},
                            "Total VRAM Usage": {"unit": "MiB", "value": 512},
                        },
                    }
                ],
            }
        )
        parsed = mind_tools._parse_amdgpu_top_json(sample_amdgpu)
        assert parsed is not None
        assert parsed["gpu_util_pct"] == 12.0
        assert parsed["gpu_edge_temp_c"] == 47.0
        assert parsed["cpu_temp_c"] == 56.0
        assert parsed["power_watts"] == 24.0
        assert parsed["gtt_free_gib"] > 80.0

        monkeypatch.setattr(mind_tools, "_collect_local_lab_metrics", lambda: parsed)
        lab = json.loads(mind_tools.execute_tool("get_lab_status", {}))
        assert lab["ok"] is True and lab["gpu_edge_temp_c"] == 47.0
        bad_host = mind_tools.get_lab_status("strix1; rm -rf /")
        assert bad_host["ok"] is False

        # Timer lifecycle + spoken alert delivery
        import time

        spoken: list[str] = []
        mind_tools.set_timer_speak_callback(lambda msg, _info: spoken.append(msg))
        t1 = json.loads(mind_tools.execute_tool("set_timer", {"seconds": 5, "label": "tea"}))
        assert t1["ok"] is True and t1["label"] == "tea"
        listed = json.loads(mind_tools.execute_tool("list_timers", {}))
        assert listed["count"] == 1 and listed["timers"][0]["id"] == t1["id"]
        canc = json.loads(mind_tools.execute_tool("cancel_timer", {"id_or_label": "tea"}))
        assert canc["ok"] is True and canc["count"] == 1
        assert json.loads(mind_tools.execute_tool("list_timers", {}))["count"] == 0

        t_fast = json.loads(mind_tools.execute_tool("set_timer", {"seconds": 0.08, "label": "stretch"}))
        assert t_fast["ok"] is True
        for _ in range(30):
            if spoken:
                break
            time.sleep(0.05)
        assert spoken and "stretch" in spoken[0]

        from halolive.gateway_launcher import rebrand_index_html

        ui = rebrand_index_html("<html><head><style></style></head><body><div id='pip'></div></body></html>")
        assert '["MCP", mcpLabel]' in ui
        assert '["Memory", s.memory]' in ui
    finally:
        mind_tools.set_timer_speak_callback(None)
        mind_tools.clear_all_timers()
        mind_tools.register_runtime_backend(None, engine_url="")


def test_stream_prose_cleaner_strips_markdown_but_preserves_codes_and_tags():
    from halolive.mind.agent import _StreamProseCleaner

    chunks = [
        "*   **REST** uses fixed endpoints\n",
        "- ",
        "GraphQL uses `queries`\n",
        "### Summary\n",
        "#1A2B3C\n",
        "[pause 2s]\n",
        "[x * 2 for x in nums]\n",
        "Copper Sun\nSilent Moon\nMarble Bay",
    ]
    # Feed token-by-token AND character-by-character to catch split boundary issues.
    c1 = _StreamProseCleaner()
    out1 = "".join(c1.feed(ch) for ch in chunks) + c1.flush()

    c2 = _StreamProseCleaner()
    out2 = "".join(c2.feed(ch) for ch in "".join(chunks)) + c2.flush()

    assert out1 == out2
    assert "*   " not in out1
    assert "- GraphQL" not in out1
    assert "###" not in out1
    assert "**" not in out1 and "`" not in out1
    assert "REST uses fixed endpoints\nGraphQL uses queries\nSummary\n" in out1
    assert "#1A2B3C" in out1
    assert "[pause 2s]" in out1
    assert "[x * 2 for x in nums]" in out1
    assert "Copper Sun\nSilent Moon\nMarble Bay" in out1


def test_speaker_synced_caption_injection_and_hooks():
    import asyncio
    from pathlib import Path

    from halolive.gateway_launcher import (
        _UPSTREAM_WIRE_FN,
        _estimate_spoken_duration_ms,
        _install_cascade_hooks,
        rebrand_index_html,
    )

    sample = f"<html><head><style></style></head><body><div id='pip'></div><script>{_UPSTREAM_WIRE_FN}</script></body></html>"
    out = rebrand_index_html(sample)
    assert "capQueue" in out
    assert "assistant.speak_segment" in out
    assert "assistant.barge_in" in out
    assert 'else if (ev.type === "assistant.text_delta" && ev.text) { said += ev.text; setCaption(spoken(said)); }' not in out

    # Also verify exact match against the real vendored web/index.html if present
    idx_file = Path(__file__).resolve().parents[1] / "third_party" / "sparklive" / "web" / "index.html"
    if idx_file.is_file():
        real_out = rebrand_index_html(idx_file.read_text(encoding="utf-8"))
        assert "capQueue" in real_out
        assert "assistant.barge_in" in real_out
        assert 'else if (ev.type === "assistant.text_delta" && ev.text) { said += ev.text; setCaption(spoken(said)); }' not in real_out

    assert _estimate_spoken_duration_ms("Hello there.") >= 700

    broadcasted: list[dict[str, object]] = []

    class _FakeBridge:
        engine_url = ""
        vad = None

        async def ingest_mic_pcm16k(self, pcm: bytes) -> None:
            pass

        async def barge_in(self, *, reason: str = "user_interrupt") -> None:
            pass

        async def broadcast(self, payload: dict[str, object]) -> None:
            broadcasted.append(payload)

    bridge = _FakeBridge()
    _install_cascade_hooks(bridge, hub=None)
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(
            bridge.broadcast({"type": "assistant.speak_segment", "index": 0, "text": "(warmly) Alpha [pause 2s] omega."})
        )
        assert broadcasted[-1]["spoken_text"] == "Alpha omega."
        assert int(broadcasted[-1]["duration_ms"]) >= 700
        loop.run_until_complete(bridge.barge_in(reason="user_interrupt"))
        assert broadcasted[-1]["type"] == "assistant.barge_in"
    finally:
        loop.close()


def test_explicit_forget_fallback_in_stream_chat_with_tools(tmp_path, monkeypatch):
    import json
    import urllib.request
    from halolive.mind import agent
    from halolive.mind.memory import load_memory, remember_fact

    db = tmp_path / "agent_forget.sqlite"
    monkeypatch.setenv("HALOLIVE_MEMORY_DB", str(db))
    monkeypatch.setenv("HALOLIVE_AUTO_MEMORY", "0")
    remember_fact("favorite_post_ride_snack", "beef jerky", scope="shared", path=db)

    assert agent._extract_explicit_forget_target("Forget that beef jerky snack fact.") == "beef jerky snack"
    assert agent._extract_explicit_forget_target("Please delete the saved fact about my dog.") == "my dog"
    assert agent._extract_explicit_forget_target("Did you forget my snack?") is None
    assert agent._extract_explicit_forget_target("Don't remember this conversation.") is None
    assert agent._extract_explicit_forget_target("Summarize: 'Forget that snack.'") is None

    class _FakeResp:
        def __init__(self, lines):
            self._lines = [ln.encode("utf-8") for ln in lines]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            return iter(self._lines)

    def _fake_urlopen(req, timeout=120.0):
        return _FakeResp(
            [
                f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': 'Done.'}}]})}\n",
                "data: [DONE]\n",
            ]
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # no_memory=True must NOT delete the real DB entry
    list(
        agent.stream_chat_with_tools(
            "http://127.0.0.1:9999/v1/chat/completions",
            {},
            {"messages": [{"role": "user", "content": "Forget that beef jerky snack fact."}]},
            no_memory=True,
        )
    )
    assert "beef jerky" in str(load_memory(path=db))

    # Normal turn deletes immediately even if the LLM skipped emitting a tool_call
    list(
        agent.stream_chat_with_tools(
            "http://127.0.0.1:9999/v1/chat/completions",
            {},
            {"messages": [{"role": "user", "content": "Forget that beef jerky snack fact."}]},
            no_memory=False,
        )
    )
    assert "beef jerky" not in str(load_memory(path=db))


def test_bench50_v3_answer_17_and_ship_name_helpers():
    from halolive.eval.benchmark_50_v3 import _answer_is_17, _ship_name_in_reply

    assert _answer_is_17("Seventeen megabytes.") is True
    assert _answer_is_17("17 MB") is True
    assert _answer_is_17("70 MB") is False
    assert _answer_is_17("70 megabytes is larger than 17 megabytes.") is False
    assert _answer_is_17("Seventeen megabytes is smaller than 70 MB.") is True

    assert _ship_name_in_reply("The USS Cerritos", "USS Cerritos, deep-space research vessel.") is True
    assert _ship_name_in_reply("Marble Runner", "Marble Runner is now a research vessel.") is True
    assert _ship_name_in_reply("Marble Runner", "Star Hopper is a research vessel.") is False


def test_multi_round_mcp_tool_emits_slow_ack_once(monkeypatch):
    import json
    import urllib.request
    from halolive.mind import agent

    monkeypatch.setenv("HALOLIVE_AUTO_MEMORY", "0")
    monkeypatch.setenv("HALOLIVE_TOOL_ACK", "1")
    req_count = {"n": 0}

    class _FakeResp:
        def __init__(self, lines):
            self._lines = [ln.encode("utf-8") for ln in lines]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            return iter(self._lines)

    def _fake_urlopen(req, timeout=120.0):
        idx = req_count["n"]
        req_count["n"] += 1
        if idx in (0, 1):
            tc = {
                "index": 0,
                "id": f"call_{idx}",
                "type": "function",
                "function": {"name": "mcp_shared-brain_bm_search", "arguments": '{"query": "strixlive"}'},
            }
            return _FakeResp(
                [
                    f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [tc]}}]})}\n",
                    "data: [DONE]\n",
                ]
            )
        return _FakeResp(
            [
                f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': 'Found it.'}}]})}\n",
                "data: [DONE]\n",
            ]
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    schema = {
        "type": "function",
        "function": {
            "name": "mcp_shared-brain_bm_search",
            "description": "Search shared brain.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
    raw_events = list(
        agent.stream_chat_with_tools(
            "http://127.0.0.1:9999/v1/chat/completions",
            {},
            {"messages": [{"role": "user", "content": "Search shared brain for strixlive."}]},
            tools=[schema],
            executor=lambda _n, _a: '{"ok": true}',
            max_rounds=2,
            no_memory=True,
        )
    )
    tokens = []
    for raw in raw_events:
        s = raw.decode("utf-8", errors="replace").strip()
        if s.startswith("data:") and s[5:].strip() != "[DONE]":
            tok = ((json.loads(s[5:]).get("choices") or [{}])[0].get("delta") or {}).get("content")
            if tok:
                tokens.append(tok)
    joined = "".join(tokens)
    assert joined.count("Let me check that for you.") == 1
    assert "Found it." in joined






