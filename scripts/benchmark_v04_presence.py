# SPDX-License-Identifier: Apache-2.0
"""Live AMD Strix Halo hardware benchmark for all 7 StrixLive v0.4 presence & duplex pillars."""

from __future__ import annotations

import base64
import io
import json
import os
import statistics
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

ENGINE = os.environ.get("HALOLIVE_ENGINE_URL", "http://127.0.0.1:8791").rstrip("/")
GATEWAY = os.environ.get("HALOLIVE_GATEWAY_URL", "http://127.0.0.1:8790").rstrip("/")


def _http_json(url: str, payload: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _wav_bytes_from_f32_16k(arr: np.ndarray) -> bytes:
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm)
    return buf.getvalue()


def bench_pillar1_reactive_listening() -> dict[str, Any]:
    """Send live 400 ms voiced audio + portrait frame into /v1/live/listen_feed and measure GPU render."""
    sr = 16000
    t = np.linspace(0, 0.4, 6400, dtype=np.float32)
    voice_like = 0.25 * (np.sin(2 * np.pi * 180 * t) + 0.5 * np.sin(2 * np.pi * 360 * t))
    pcm16 = (np.clip(voice_like, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    pcm_b64 = base64.b64encode(pcm16).decode("ascii")

    # Optional real face image for user_motion branch
    frame_b64 = ""
    for cand in [
        Path.home() / ".config/halolive/entities/amanda/portrait.png",
        Path.home() / "halolive-0.2/assets/amanda.png",
    ]:
        if cand.is_file():
            frame_b64 = base64.b64encode(cand.read_bytes()).decode("ascii")
            break

    before = _http_json(f"{ENGINE}/v1/presence/status")["reactive_listening"]
    start_blocks = int(before.get("blocks") or 0)

    # Push 4 consecutive 400 ms reactive listening blocks (audio-only & audio+motion)
    post_results = []
    for idx in range(4):
        body: dict[str, Any] = {"pcm16_b64": pcm_b64}
        if frame_b64 and idx % 2 == 0:
            body["frame_b64"] = frame_b64
        post_results.append(_http_json(f"{ENGINE}/v1/live/listen_feed", body))
        time.sleep(0.25)

    # Wait up to 2.5s for worker to finish rendering queued reactive blocks (e.g. if portrait reload was active)
    deadline = time.monotonic() + 2.5
    after = before
    while time.monotonic() < deadline:
        after = _http_json(f"{ENGINE}/v1/presence/status")["reactive_listening"]
        if int(after.get("blocks") or 0) > start_blocks:
            break
        time.sleep(0.15)
    health = _http_json(f"{ENGINE}/health")
    af_stats = (health.get("models") or {}).get("avatarforcing", {}).get("last_stats") or {}

    return {
        "ok": int(after.get("blocks") or 0) > start_blocks,
        "blocks_delta": int(after.get("blocks") or 0) - start_blocks,
        "last_reactive_ms": after.get("last_ms"),
        "est_fps": round(10000.0 / float(after["last_ms"]), 1) if after.get("last_ms") else None,
        "af_last_stats": af_stats,
        "queued_ok": sum(1 for r in post_results if r.get("queued")),
        "with_user_motion_frame": bool(frame_b64),
    }


def bench_pillar2_smart_turn_cpu() -> dict[str, Any]:
    """Benchmark Smart Turn v3.2 CPU ONNX latency & real finished vs unfinished speech clips."""
    from halolive.engine.tts import synthesize_pcm
    from halolive.turn_detector import get_smart_turn_detector

    det = get_smart_turn_detector()
    if not det.available:
        return {"ok": False, "error": "smart_turn_model_missing"}

    # Warm up ONNX session once
    det.predict(np.zeros(16000, dtype=np.float32))

    # Synthesize real English full sentences and mid-sentence truncated cuts so prosody is genuine
    cases = [
        ("complete", "What is the weather in Austin today?", 1.0),
        ("complete", "Sure, go ahead and send that message now.", 1.0),
        ("complete", "Thanks, that answers my question completely.", 1.0),
        ("incomplete", "I was thinking maybe we should go to the coffee shop downtown after the meeting.", 0.45),
        ("incomplete", "Wait, before you send that email, can you check whether the server is still running?", 0.45),
        ("incomplete", "So the main reason I wanted to ask about the graphics card benchmark is because it ran fast.", 0.42),
    ]
    results = []
    latencies = []
    for label, text, frac in cases:
        _pcm44, pcm16 = synthesize_pcm(text, backend="kokoro")
        if frac < 1.0:
            pcm16 = pcm16[: max(4800, int(len(pcm16) * frac))]
        wav = _wav_bytes_from_f32_16k(pcm16)
        pred = det.predict(wav)
        latencies.append(float(pred["latency_ms"]))
        results.append(
            {
                "expected": label,
                "text": text if frac >= 1.0 else f"{text[:42]}... (cut {int(frac*100)}%)",
                "complete": pred["complete"],
                "probability": pred["probability"],
                "latency_ms": pred["latency_ms"],
            }
        )
    comp_probs = [r["probability"] for r in results if r["expected"] == "complete"]
    incomp_probs = [r["probability"] for r in results if r["expected"] == "incomplete"]
    return {
        "ok": True,
        "model": det.model_path.name,
        "threads": det.num_threads,
        "median_ms": round(statistics.median(latencies), 2),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
        "complete_mean_prob": round(statistics.mean(comp_probs), 4) if comp_probs else None,
        "incomplete_mean_prob": round(statistics.mean(incomp_probs), 4) if incomp_probs else None,
        "cases": results,
    }


def bench_pillar3_streaming_tts_live() -> dict[str, Any]:
    """Compare live /v1/live/speak TTFA with streaming_tts=False vs streaming_tts=True."""
    prompt = (
        "Hey Ian, all seven presence upgrades are live on Strix Halo right now, "
        "and first-audio streaming cuts the wait down to a fraction of a second."
    )
    # Warm up once
    _http_json(f"{ENGINE}/v1/live/speak", {"text": "Ready.", "mood": "warm"}, timeout=45.0)
    time.sleep(0.3)
    _http_json(f"{ENGINE}/v1/live/barge_in", {})

    # 1) Measure non-streaming baseline
    _http_json(f"{ENGINE}/v1/capabilities", {"presence": {"streaming_tts": False}})
    non_stream_ms = []
    for _ in range(2):
        t0 = time.perf_counter()
        res_ns = _http_json(f"{ENGINE}/v1/live/speak", {"text": prompt, "mood": "warm"}, timeout=45.0)
        non_stream_ms.append(round((time.perf_counter() - t0) * 1000.0, 1))
        _http_json(f"{ENGINE}/v1/live/barge_in", {})
        time.sleep(0.25)

    # 2) Measure true token-chunk streaming (let final run complete fully so we inspect multi-chunk count!)
    _http_json(f"{ENGINE}/v1/capabilities", {"presence": {"streaming_tts": True}})
    stream_ms = []
    stream_meta: dict[str, Any] = {}
    for idx in range(3):
        t0 = time.perf_counter()
        res_s = _http_json(f"{ENGINE}/v1/live/speak", {"text": prompt, "mood": "warm"}, timeout=45.0)
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        stream_ms.append(dt)
        stream_meta = res_s
        if idx < 2:
            time.sleep(0.5)
            _http_json(f"{ENGINE}/v1/live/barge_in", {})
            time.sleep(0.25)
        else:
            # Wait for full utterance background streaming to finish so stream_stats reflects all chunks
            time.sleep(6.0)
            _http_json(f"{ENGINE}/v1/live/barge_in", {})

    pres = _http_json(f"{ENGINE}/v1/presence/status")
    ns_med = round(statistics.median(non_stream_ms), 1)
    s_med = round(statistics.median(stream_ms), 1)
    speedup = round(ns_med / max(s_med, 1.0), 2)
    return {
        "ok": bool(stream_meta.get("streaming")) and s_med < ns_med,
        "tts_backend": stream_meta.get("tts_backend"),
        "non_streaming_ttfa_ms": non_stream_ms,
        "non_streaming_median_ms": ns_med,
        "streaming_ttfa_ms": stream_ms,
        "streaming_median_ms": s_med,
        "ttfa_speedup_x": speedup,
        "ttfa_saved_ms": round(ns_med - s_med, 1),
        "stream_stats": pres.get("tts_streaming"),
    }


def bench_pillar4_visual_presence() -> dict[str, Any]:
    """Benchmark CPU VisualPresenceTracker on real portrait via /v1/presence/frame (0% GPU)."""
    img_path = None
    for cand in [
        Path.home() / ".config/halolive/entities/amanda/portrait.png",
        Path.home() / "halolive-0.2/assets/amanda.png",
    ]:
        if cand.is_file():
            img_path = cand
            break
    if img_path is None:
        return {"ok": False, "error": "portrait_not_found"}

    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    lats = []
    last_out: dict[str, Any] = {}
    for _ in range(5):
        out = _http_json(f"{ENGINE}/v1/presence/frame", {"frame_b64": b64})
        last_out = out
        if out.get("latency_ms") is not None:
            lats.append(float(out["latency_ms"]))
    return {
        "ok": bool(last_out.get("ok")) and bool(last_out.get("user_present")),
        "detector": last_out.get("detector"),
        "user_present": last_out.get("user_present"),
        "looking_at_avatar": last_out.get("looking_at_avatar"),
        "smile_score": last_out.get("smile_score"),
        "head_yaw_deg": last_out.get("head_yaw_deg"),
        "head_pitch_deg": last_out.get("head_pitch_deg"),
        "median_cpu_ms": round(statistics.median(lats), 2) if lats else None,
        "min_cpu_ms": round(min(lats), 2) if lats else None,
        "max_cpu_ms": round(max(lats), 2) if lats else None,
    }


def bench_pillar5_prosody_and_polish() -> dict[str, Any]:
    """Benchmark CPU prosody analyzer latency + audio polish leveling."""
    from halolive.engine.prosody import analyze_user_prosody
    from halolive.engine.tts import polish_speech_audio

    sr = 16000
    t = np.linspace(0, 1.8, int(1.8 * sr), dtype=np.float32)
    mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.5 * t)
    f_inst = 155.0 + 95.0 * np.sin(2.0 * np.pi * 2.1 * t)
    excited = 0.35 * mod * np.sin(2.0 * np.pi * np.cumsum(f_inst) / sr)
    lats = []
    res = {}
    for _ in range(10):
        res = analyze_user_prosody(excited)
        lats.append(float(res["latency_ms"]))

    raw_q = 0.04 * np.sin(2.0 * np.pi * 240.0 * np.linspace(0, 1.0, 24000, dtype=np.float32))
    pol = polish_speech_audio(raw_q, sample_rate=24000)
    rms_before = float(np.sqrt(np.mean(raw_q**2)))
    rms_after = float(np.sqrt(np.mean(pol**2)))
    return {
        "ok": res.get("tone") in ("excited", "laughing", "emphatic", "rushed") and rms_after > rms_before * 1.5,
        "detected_tone": res.get("tone"),
        "suggested_mood": res.get("suggested_mood"),
        "median_cpu_ms": round(statistics.median(lats), 2),
        "rms_before": round(rms_before, 4),
        "rms_after": round(rms_after, 4),
    }


def bench_pillar6_ui_assets() -> dict[str, Any]:
    """Verify live gateway serves Pillar 6 WebGL CAS shader, backdrop CSS, and v0.4 Settings toggles."""
    with urllib.request.urlopen(f"{GATEWAY}/", timeout=10) as r:
        html = r.read().decode("utf-8", errors="ignore")
    checks = {
        "webgl_cas_module": "initVisualEnhance" in html,
        "webgl_canvas_id": "strixEnhanceCanvas" in html,
        "ambient_backdrop_css": "strix-ambient-backdrop" in html,
        "settings_presence_panel": "Realtime Presence &amp; Duplex (v0.4)" in html,
        "brain_mode_selector": 'data-pres-sel="brain_mode"' in html,
    }
    return {"ok": all(checks.values()), "checks": checks}


def bench_pillar7_duplex_and_3dgs() -> dict[str, Any]:
    """Verify Hangout/Cascade mode switching & /v1/video/backends 3DGS bridge endpoint live."""
    vb = _http_json(f"{GATEWAY}/v1/video/backends")
    _http_json(f"{GATEWAY}/v1/capabilities", {"presence": {"brain_mode": "hangout"}})
    st_h = _http_json(f"{GATEWAY}/v1/presence/status")["duplex"]
    _http_json(f"{GATEWAY}/v1/capabilities", {"presence": {"brain_mode": "cascade"}})
    st_c = _http_json(f"{GATEWAY}/v1/presence/status")["duplex"]
    return {
        "ok": bool(vb.get("ok")) and st_h.get("brain_mode") == "hangout" and st_c.get("brain_mode") == "cascade",
        "video_backends": [b["id"] for b in vb.get("backends", [])],
        "hangout_effective": st_h.get("effective_mode"),
        "cascade_effective": st_c.get("effective_mode"),
        "moshi_installed": st_c.get("moshi_installed"),
    }


def main() -> int:
    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engine": ENGINE,
        "gateway": GATEWAY,
        "pillars": {},
    }
    runners = [
        ("pillar1_reactive_listening", bench_pillar1_reactive_listening),
        ("pillar2_smart_turn_cpu", bench_pillar2_smart_turn_cpu),
        ("pillar3_streaming_tts", bench_pillar3_streaming_tts_live),
        ("pillar4_visual_presence", bench_pillar4_visual_presence),
        ("pillar5_prosody_polish", bench_pillar5_prosody_and_polish),
        ("pillar6_webgl_backdrop_ui", bench_pillar6_ui_assets),
        ("pillar7_duplex_3dgs", bench_pillar7_duplex_and_3dgs),
    ]
    all_ok = True
    for name, fn in runners:
        try:
            res = fn()
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        report["pillars"][name] = res
        all_ok = all_ok and bool(res.get("ok"))
        print(f"[{ 'PASS' if res.get('ok') else 'FAIL' }] {name}: {json.dumps(res)}", flush=True)

    report["all_ok"] = all_ok
    out_path = os.environ.get("HALOLIVE_BENCH_OUT", "").strip()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
