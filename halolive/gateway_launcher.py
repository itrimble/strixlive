# SPDX-License-Identifier: Apache-2.0
"""Launcher wrapper for SparkLive's vendored gateway without editing third_party/sparklive/.

Injects HaloVAD (Silero ONNX / tightened EnergyVAD) into ``bridge.call_session``
and optionally swaps the turn-based cascade for native full-duplex Moshi S2S when
``HALOLIVE_BRAIN=moshi``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from halolive.vad import HaloVAD, IncompleteTurnMerger


def _estimate_spoken_duration_ms(text: str) -> int:
    """Estimate spoken audio duration in milliseconds for fallback caption pacing."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return 0
    punct = sum(120 for c in clean if c in ",;:") + sum(240 for c in clean if c in ".!?")
    ms = int(round((len(clean) / 14.5) * 1000.0 + punct))
    return max(700, min(30000, ms))


def _fetch_last_spoken_duration_ms(engine_url: str, spoken_text: str) -> int:
    """Fetch measured audio duration from engine /health (80 ms timeout) with safe fallback."""
    url = (engine_url or "").strip().rstrip("/")
    if url:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=0.08) as resp:
                h = json.loads(resp.read().decode("utf-8", errors="replace"))
            ls = h.get("last_spoken")
            if isinstance(ls, dict) and ls.get("duration_ms"):
                ls_txt = " ".join(str(ls.get("text") or "").split())
                if not ls_txt or ls_txt == spoken_text or spoken_text in ls_txt or ls_txt in spoken_text:
                    return max(400, int(round(float(ls["duration_ms"]))))
            tts = h.get("tts")
            if isinstance(tts, dict) and tts.get("last_audio_s"):
                return max(400, int(round(float(tts["last_audio_s"]) * 1000.0)))
        except Exception:
            pass
    return _estimate_spoken_duration_ms(spoken_text)


def _ensure_sparklive_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    sparklive_root = repo_root / "third_party" / "sparklive"
    if str(sparklive_root) not in sys.path:
        sys.path.insert(0, str(sparklive_root))
    return sparklive_root


class MoshiDuplexWorker:
    """Streams 16 kHz mic PCM into MoshiBrain and forwards 400 ms PCM blocks to Halo Live."""

    def __init__(self, *, engine_url: str, bridge: Any, hub: Any, loop: asyncio.AbstractEventLoop) -> None:
        self.engine_url = engine_url.rstrip("/")
        self.bridge = bridge
        self.hub = hub
        self.loop = loop
        self._in_q: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._reset_ev = threading.Event()
        self._speaking = False
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="halolive-moshi-duplex"
        )
        self._thread.start()

    def push_pcm16k(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes or self._stop.is_set():
            return
        try:
            self._in_q.put_nowait(pcm_bytes)
        except queue.Full:
            try:
                self._in_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._in_q.put_nowait(pcm_bytes)
            except queue.Full:
                pass

    def reset(self) -> None:
        while not self._in_q.empty():
            try:
                self._in_q.get_nowait()
            except queue.Empty:
                break
        self._reset_ev.set()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._in_q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=3.0)

    def _emit_caption(self, piece: str) -> None:
        if not piece or self.loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(
            self.bridge.broadcast({"type": "assistant.text_delta", "text": piece}),
            self.loop,
        )

    def _post_pcm_block(self, pcm24: np.ndarray, *, onset: bool) -> None:
        s16 = (np.clip(pcm24, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
        payload = json.dumps(
            {
                "pcm_b64": base64.b64encode(s16).decode("ascii"),
                "sample_rate": 24000,
                "format": "s16le",
                "mood": "warm",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.engine_url}/v1/live/play_pcm",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200 and onset and self.hub is not None:
                if hasattr(self.hub, "trim_idle_for_speech_onset"):
                    self.loop.call_soon_threadsafe(self.hub.trim_idle_for_speech_onset)

    def _run_loop(self) -> None:
        from scipy.signal import resample_poly
        from halolive.s2s.moshi_brain import MOSHI_FRAME_SAMPLES, MoshiBrain

        repo = os.environ.get("HALOLIVE_MOSHI_REPO", "kyutai/moshika-pytorch-bf16").strip()
        quant = os.environ.get("HALOLIVE_MOSHI_QUANT", "int8").strip()
        compile_lm = os.environ.get("HALOLIVE_MOSHI_COMPILE", "0").strip() == "1"

        brain = MoshiBrain(repo=repo, quant=quant, compile_lm=compile_lm)
        brain.warmup(steps=4)

        res24 = np.zeros(0, dtype=np.float32)
        out_block: list[np.ndarray] = []
        try:
            while not self._stop.is_set():
                if self._reset_ev.is_set():
                    self._reset_ev.clear()
                    brain.reset()
                    res24 = np.zeros(0, dtype=np.float32)
                    out_block.clear()
                    self._speaking = False

                try:
                    raw = self._in_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if raw is None:
                    break

                arr16 = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if arr16.size == 0:
                    continue
                arr24 = resample_poly(arr16, 3, 2).astype(np.float32, copy=False)
                res24 = np.concatenate([res24, arr24]) if res24.size else arr24

                while res24.size >= MOSHI_FRAME_SAMPLES and not self._stop.is_set():
                    frame = res24[:MOSHI_FRAME_SAMPLES]
                    res24 = res24[MOSHI_FRAME_SAMPLES:]
                    out_pcm, piece, _ms = brain.step_frame_24k(frame)
                    if piece:
                        self._emit_caption(piece)
                    out_block.append(out_pcm)
                    if len(out_block) >= 5:
                        cat = np.concatenate(out_block)
                        out_block.clear()
                        rms = float(np.sqrt(np.mean(cat * cat))) if cat.size else 0.0
                        if rms >= 0.004 or self._speaking:
                            onset = not self._speaking and rms >= 0.004
                            self._speaking = rms >= 0.003
                            try:
                                self._post_pcm_block(cat, onset=onset)
                            except Exception:
                                pass
        finally:
            brain.close()


_VISUAL_QUERY_RE = re.compile(
    r"\b(?:can you see(?: me)?|do you see|what do you see|see what|look at (?:me|this|that|behind)|"
    r"look behind|what am i (?:holding(?:\s+up)?|wearing)|hold(?:ing)?\s+up|what'?s in my hand|what is in my hand|"
    r"what is this|what'?s this|what color|what shape|read this|recognize this|"
    r"my shirt|my face|my glasses|my desk|my room|my background|behind me|"
    r"in my hand|on (?:the )?camera|webcam)\b",
    re.IGNORECASE,
)


def _should_attach_camera(user_text: str, mode: str = "smart") -> bool:
    clean_mode = (mode or "smart").strip().lower()
    if clean_mode == "off":
        return False
    if clean_mode == "always":
        return True
    return bool(_VISUAL_QUERY_RE.search(user_text or ""))


def _install_cascade_hooks(
    bridge_obj: Any,
    hub: Any,
    *,
    latency_box: dict[str, Any] | None = None,
) -> None:
    """Wire speaking-aware echo guard, smart vision, incomplete-clause merge, and latency tracking."""
    post_speech_guard_s = max(0.0, float(os.environ.get("HALOLIVE_ECHO_GUARD_MS", "650")) / 1000.0)
    vision_mode = os.environ.get("HALOLIVE_VOICE_VISION", "smart").strip().lower() or "smart"
    state: dict[str, Any] = {
        "last_speaking_at": 0.0,
        "turn_t0": 0.0,
        "hold_task": None,
        "pending_cam": False,
        "stt_task": None,
    }
    merger = IncompleteTurnMerger()
    lat = latency_box if latency_box is not None else {}

    def _wrap_adapter_vision(adapter: Any) -> None:
        if adapter is None or getattr(adapter, "_halolive_vision_wrapped", False):
            return
        orig_stream = getattr(adapter, "stream_turn", None)
        if orig_stream is None:
            return

        async def _vision_stream_turn(
            user_text: str,
            *,
            system_hint: str = "",
            history: list[dict[str, str]] | None = None,
            snapshot_b64: str | None = None,
            cancel_event: asyncio.Event | None = None,
            **extra: Any,
        ) -> Any:
            if snapshot_b64 is None and _should_attach_camera(user_text, vision_mode):
                cam_b64 = str(getattr(bridge_obj, "_latest_cam_b64", "") or "")
                cam_at = float(getattr(bridge_obj, "_latest_cam_at", 0.0) or 0.0)
                if cam_b64 and (time.time() - cam_at) <= 15.0:
                    snapshot_b64 = cam_b64
                    print(
                        f"[halolive-call] vision_attached bytes={len(cam_b64)} text={user_text[:60]!r}",
                        flush=True,
                    )
            async for ev in orig_stream(
                user_text,
                system_hint=system_hint,
                history=history,
                snapshot_b64=snapshot_b64,
                cancel_event=cancel_event,
                **extra,
            ):
                yield ev

        adapter._halolive_vision_wrapped = True
        adapter.stream_turn = _vision_stream_turn

    orig_use_config = getattr(bridge_obj, "_use_config", None)
    if orig_use_config is not None:

        async def _wrapped_use_config(patch: dict[str, Any]) -> None:
            await orig_use_config(patch)
            _wrap_adapter_vision(getattr(bridge_obj, "adapter", None))

        bridge_obj._use_config = _wrapped_use_config

    _wrap_adapter_vision(getattr(bridge_obj, "adapter", None))

    def _is_echo_guarded() -> bool:
        speaking = False
        if hub is not None:
            speaking = bool(
                getattr(hub, "speaking_hint", False)
                or getattr(hub, "_last_broadcast_was_speaking", False)
                or getattr(hub, "_speech_prefilling", False)
                or any(getattr(f, "is_speaking", False) for f in list(getattr(hub, "frame_q", ())))
            )
        turn_task = getattr(bridge_obj, "_turn_task", None)
        if turn_task is not None and not turn_task.done():
            speaking = True
        now = time.monotonic()
        if speaking:
            state["last_speaking_at"] = now
            return True
        last_at = state["last_speaking_at"]
        return last_at > 0.0 and (now - last_at) < post_speech_guard_s

    orig_ingest = bridge_obj.ingest_mic_pcm16k
    orig_barge_in = bridge_obj.barge_in
    orig_broadcast = bridge_obj.broadcast
    orig_launch_turn = getattr(bridge_obj, "_launch_turn", None)

    def _cancel_hold() -> None:
        ht = state.get("hold_task")
        if ht is not None and not ht.done():
            ht.cancel()
        state["hold_task"] = None

    if orig_launch_turn is not None and hasattr(bridge_obj, "_session"):

        async def _stt_and_merge(audio_wav: bytes, attach_camera: bool) -> None:
            import aiohttp

            _cancel_hold()
            try:
                http = await bridge_obj._session()
                async with http.post(
                    f"{bridge_obj.engine_url}/v1/audio/transcriptions",
                    data=audio_wav,
                    headers={"Content-Type": "audio/wav"},
                    timeout=aiohttp.ClientTimeout(total=15.0),
                ) as r:
                    if r.status != 200:
                        orig_launch_turn(audio_wav=audio_wav, attach_camera=attach_camera)
                        return
                    stt = await r.json()
            except Exception:
                orig_launch_turn(audio_wav=audio_wav, attach_camera=attach_camera)
                return

            user_text = str(stt.get("text") or "").strip()
            if not user_text:
                return
            action, merged = merger.accept_transcript(user_text)
            if action == "hold":
                state["pending_cam"] = bool(state.get("pending_cam") or attach_camera)
                hold_s = merger.hold_ms / 1000.0
                print(
                    f"[halolive-call] incomplete_hold ms={merger.hold_ms} text={user_text!r}",
                    flush=True,
                )

                async def _flush_after_hold() -> None:
                    try:
                        await asyncio.sleep(hold_s)
                    except asyncio.CancelledError:
                        return
                    flushed = merger.flush_timeout()
                    cam_flag = bool(state.pop("pending_cam", False))
                    if flushed:
                        print(f"[halolive-call] incomplete_timeout_commit text={flushed!r}", flush=True)
                        orig_launch_turn(text=flushed, attach_camera=cam_flag)

                state["hold_task"] = asyncio.create_task(_flush_after_hold())
                return

            if action == "commit" and merged:
                cam_flag = bool(attach_camera or state.pop("pending_cam", False))
                orig_launch_turn(text=merged, attach_camera=cam_flag)

        def _merging_launch_turn(
            *, text: str = "", audio_wav: bytes | None = None, attach_camera: bool = False
        ) -> Any:
            if audio_wav and not (text or "").strip() and merger.hold_ms > 0:
                prev_stt = state.get("stt_task")
                if prev_stt is not None and not prev_stt.done():
                    prev_stt.cancel()
                t = asyncio.create_task(_stt_and_merge(audio_wav, attach_camera))
                state["stt_task"] = t
                return t
            _cancel_hold()
            merger.reset()
            return orig_launch_turn(text=text, audio_wav=audio_wav, attach_camera=attach_camera)

        bridge_obj._launch_turn = _merging_launch_turn

    async def _guarded_ingest(pcm_bytes: bytes) -> None:
        vad = getattr(bridge_obj, "vad", None)
        if vad is not None and hasattr(vad, "set_speaking"):
            vad.set_speaking(_is_echo_guarded())
        await orig_ingest(pcm_bytes)

    async def _logged_barge_in(*, reason: str = "user_interrupt") -> None:
        _cancel_hold()
        merger.reset()
        state["last_speaking_at"] = 0.0
        vad = getattr(bridge_obj, "vad", None)
        rms = float(getattr(vad, "last_rms", 0.0) or 0.0)
        prob = float(getattr(vad, "last_prob", 0.0) or 0.0)
        if vad is not None and hasattr(vad, "set_speaking"):
            vad.set_speaking(False)
        tb0 = time.monotonic()
        print(f"[halolive-call] barge_in reason={reason} rms={rms:.0f} prob={prob:.2f}", flush=True)
        await orig_barge_in(reason=reason)
        lat["barge_in_ms"] = round((time.monotonic() - tb0) * 1000.0, 1)
        try:
            await orig_broadcast({"type": "assistant.barge_in", "reason": reason})
        except Exception:
            pass

    async def _logged_broadcast(payload: dict[str, Any]) -> None:
        ev_type = payload.get("type")
        vad = getattr(bridge_obj, "vad", None)
        out_payload = payload
        if ev_type == "user.speech_start":
            _cancel_hold()
            rms = float(getattr(vad, "last_rms", 0.0) or 0.0)
            prob = float(getattr(vad, "last_prob", 0.0) or 0.0)
            guarded = bool(getattr(vad, "_speaking", False))
            print(
                f"[halolive-call] speech_start rms={rms:.0f} prob={prob:.2f} guarded={guarded}",
                flush=True,
            )
        elif ev_type == "user.transcript":
            state["turn_t0"] = time.monotonic()
            stats = getattr(vad, "last_utterance_stats", None) or {}
            print(
                f"[halolive-call] user.transcript text={str(payload.get('text') or '')!r} vad={stats}",
                flush=True,
            )
        elif ev_type == "assistant.speak_segment":
            from halolive.engine.tts import clean_for_tts

            spoken_text = clean_for_tts(str(payload.get("text") or ""), backend="kokoro")
            raw_dur = payload.get("duration_ms")
            if isinstance(raw_dur, (int, float)) and raw_dur > 0:
                dur_ms = int(round(float(raw_dur)))
            elif spoken_text:
                eng_url = str(getattr(bridge_obj, "engine_url", "") or "")
                dur_ms = await asyncio.to_thread(_fetch_last_spoken_duration_ms, eng_url, spoken_text)
            else:
                dur_ms = 0
            out_payload = dict(payload)
            out_payload["spoken_text"] = spoken_text
            out_payload["duration_ms"] = dur_ms
            if payload.get("index") == 0:
                dt_ms = (time.monotonic() - state["turn_t0"]) * 1000.0 if state["turn_t0"] > 0.0 else -1.0
                if dt_ms >= 0.0:
                    lat["first_audio_ms"] = round(dt_ms, 1)
                    from halolive.mind.tools import record_turn_latency

                    record_turn_latency(dt_ms)
                print(
                    f"[halolive-call] speak_seg0 dt_ms={dt_ms:.1f} dur_ms={dur_ms} text={spoken_text!r}",
                    flush=True,
                )
        elif ev_type == "assistant.turn_end":
            dt_ms = (time.monotonic() - state["turn_t0"]) * 1000.0 if state["turn_t0"] > 0.0 else -1.0
            if dt_ms >= 0.0:
                lat["turn_total_ms"] = round(dt_ms, 1)
            print(f"[halolive-call] turn_end dt_ms={dt_ms:.1f}", flush=True)
        await orig_broadcast(out_payload)

    bridge_obj.ingest_mic_pcm16k = _guarded_ingest
    bridge_obj.barge_in = _logged_barge_in
    bridge_obj.broadcast = _logged_broadcast


_PIP_ENHANCE_CSS = """
#pip { cursor: grab; touch-action: none; user-select: none; z-index: 30; }
#pip.pip-custom { right: auto !important; bottom: auto !important; transition: none !important; aspect-ratio: auto !important; }
#pip.pip-dragging { cursor: grabbing; box-shadow: 0 24px 60px rgba(0,0,0,.72); border-color: rgba(255,255,255,.35); }
#pip-tools { position: absolute; top: 6px; right: 6px; display: flex; gap: 4px; opacity: 0; transition: opacity .18s ease; z-index: 4; }
#pip:hover #pip-tools, #pip.pip-dragging #pip-tools { opacity: 1; }
.pip-btn { height: 22px; padding: 0 7px; border: 1px solid rgba(255,255,255,.22); border-radius: 999px;
  background: rgba(12,15,24,.72); color: rgba(255,255,255,.9); font: 600 10.5px/1 system-ui,sans-serif;
  cursor: pointer; backdrop-filter: blur(8px); }
.pip-btn:hover { background: rgba(255,255,255,.22); color: #fff; }
#pip-resize { position: absolute; right: 2px; bottom: 2px; width: 20px; height: 20px; cursor: nwse-resize; z-index: 4;
  opacity: 0; transition: opacity .18s ease; }
#pip:hover #pip-resize, #pip.pip-dragging #pip-resize { opacity: 1; }
#pip-resize::after { content: ""; position: absolute; right: 5px; bottom: 5px; width: 8px; height: 8px;
  border-right: 2px solid rgba(255,255,255,.78); border-bottom: 2px solid rgba(255,255,255,.78); border-bottom-right-radius: 2px; }
#pipLocalCam { width: 100%; height: 100%; object-fit: cover; display: none; }
#pip.pip-mirrored #selfCam, #pip.pip-mirrored #pipLocalCam { transform: scaleX(-1) !important; }
#pip.pip-unmirrored #selfCam, #pip.pip-unmirrored #pipLocalCam { transform: none !important; }
.pip-btn.on { background: rgba(34,211,238,.28); border-color: rgba(34,211,238,.65); color: #fff; }
#strix-stack-wrap { margin-top: 6px; }
.strix-av-grid { display: grid; gap: 10px; margin: 0 0 22px; }
.strix-av-row { display: grid; grid-template-columns: 78px 1fr; align-items: center; gap: 10px; font-size: 13.5px; }
.strix-av-row label { color: var(--mute); }
.strix-av-select { width: 100%; min-width: 0; height: 34px; padding: 0 10px; border-radius: 10px;
  border: 1px solid rgba(255,255,255,.16); background: rgba(16,20,33,.9); color: #eef2ff;
  font: 12.5px var(--mono, ui-monospace, monospace); outline: none; }
.strix-av-select:focus { border-color: rgba(34,211,238,.65); }
.strix-cap-row { display: flex; align-items: center; justify-content: space-between; margin: 0 0 12px; }
.strix-cap-row .cap { margin: 0; }
#strixTelemetryPill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
  border-radius: 999px; border: 1px solid rgba(255,255,255,.14); background: rgba(16,20,33,.68);
  color: rgba(226,232,240,.9); font: 12px/1 var(--mono, ui-monospace, monospace);
  backdrop-filter: blur(12px); white-space: nowrap; }
#strixTelemetryPill .dot { width: 6px; height: 6px; border-radius: 50%; background: #34d399; }
.strix-mem-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 0 0 12px; }
.strix-mem-search { width: 100%; height: 36px; padding: 0 11px; border-radius: 10px;
  border: 1px solid rgba(255,255,255,.16); background: rgba(16,20,33,.9); color: #eef2ff;
  font: 13.5px system-ui,sans-serif; outline: none; margin-bottom: 10px; }
.strix-mem-badge { font: 11px var(--mono, ui-monospace, monospace); color: #94a3b8;
  padding: 4px 8px; border-radius: 8px; background: rgba(255,255,255,.06); }
.strix-mem-item { padding: 10px 11px; margin-bottom: 8px; border-radius: 10px;
  background: rgba(0,0,0,.28); border: 1px solid rgba(255,255,255,.08); }
.strix-mem-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12.5px; color: #cbd5e1; }
.strix-mem-head strong { color: #f8fafc; font-weight: 600; }
.strix-mem-val { margin-top: 4px; font-size: 13.5px; color: #e2e8f0; line-height: 1.4; }
.strix-mem-meta { margin-top: 4px; font: 11px var(--mono, ui-monospace, monospace); color: #64748b; }
.strix-mem-actions { display: flex; gap: 6px; flex: none; }
.strix-mv2-box { margin-top: 18px; padding-top: 14px; border-top: 1px solid rgba(255,255,255,.1); }
.strix-mv2-compare { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
.strix-mv2-card { min-width: 0; overflow-wrap: anywhere; border-radius: 10px; padding: 8px; background: rgba(0,0,0,.32); border: 1px solid rgba(255,255,255,.08); text-align: center; }
.strix-mv2-box input[type="range"] { margin: 0; min-width: 0; }
.strix-av-row.strix-take { grid-template-columns: auto minmax(0,1fr) auto; gap: 6px; }
.strix-mv2-box button:disabled { opacity: .48; cursor: default; }
.strix-mv2-card video { width: 100%; border-radius: 8px; background: #000; aspect-ratio: 1; object-fit: cover; }
.strix-mv2-card small { display: block; margin-top: 4px; font: 11px var(--mono, ui-monospace, monospace); color: #94a3b8; }
#strixAccessBtn, #strixStageBtn {
  height: 30px; padding: 0 11px; border-radius: 999px; border: 1px solid rgba(255,255,255,.16);
  background: rgba(15,23,42,.78); color: #e2e8f0; font: 600 12px/1 system-ui,sans-serif;
  cursor: pointer; backdrop-filter: blur(10px); display: inline-flex; align-items: center; gap: 6px;
}
#strixAccessBtn:hover, #strixStageBtn:hover { border-color: rgba(56,189,248,.6); color: #fff; }
#strixAccessModal {
  position: fixed; inset: 0; z-index: 90; background: rgba(2,6,23,.74); backdrop-filter: blur(10px);
  display: flex; align-items: center; justify-content: center; padding: 20px;
}
#strixAccessModal[hidden] { display: none; }
.strix-acc-shell {
  width: min(920px, 96vw); height: min(640px, 88vh); border-radius: 18px; overflow: hidden;
  background: #0f172a; border: 1px solid rgba(148,163,184,.25);
  box-shadow: 0 28px 80px rgba(0,0,0,.65); display: grid; grid-template-columns: 225px minmax(0,1fr);
  color: #f1f5f9; font-family: system-ui,-apple-system,sans-serif;
}
.strix-acc-side {
  background: #0b1222; border-right: 1px solid rgba(148,163,184,.14);
  padding: 16px 12px; display: flex; flex-direction: column; gap: 6px; overflow-y: auto;
}
.strix-acc-search {
  width: 100%; height: 34px; border-radius: 9px; border: 1px solid rgba(148,163,184,.2);
  background: rgba(15,23,42,.9); color: #f8fafc; padding: 0 10px; font-size: 13px; margin-bottom: 10px;
}
.strix-acc-nav {
  text-align: left; padding: 9px 11px; border-radius: 9px; border: 0; background: transparent;
  color: #cbd5e1; font-size: 13.5px; font-weight: 500; cursor: pointer; display: flex; align-items: center; justify-content: space-between;
}
.strix-acc-nav:hover { background: rgba(255,255,255,.06); color: #fff; }
.strix-acc-nav.on { background: rgba(56,189,248,.16); color: #67e8f9; font-weight: 600; }
.strix-acc-main { padding: 20px 24px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px; }
.strix-acc-top { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.strix-acc-top h2 { font-size: 16px; font-weight: 700; color: #f8fafc; margin: 0; }
.strix-acc-close {
  width: 30px; height: 30px; border-radius: 8px; border: 1px solid rgba(148,163,184,.2);
  background: rgba(255,255,255,.05); color: #e2e8f0; cursor: pointer; font-size: 15px;
}
.strix-acc-hero {
  display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 16px 18px;
  border-radius: 14px; background: rgba(30,41,59,.68); border: 1px solid rgba(148,163,184,.18);
}
.strix-acc-hero h3 { margin: 0 0 4px; font-size: 18px; color: #f8fafc; }
.strix-acc-hero p { margin: 0; font-size: 13.5px; color: #cbd5e1; max-width: 470px; }
.strix-ring { position: relative; width: 68px; height: 68px; flex: none; display: grid; place-items: center; }
.strix-ring svg { position: absolute; inset: 0; transform: rotate(-90deg); }
.strix-ring-txt { text-align: center; font: 700 13px/1.1 system-ui,sans-serif; color: #34d399; }
.strix-ring-txt small { display: block; font-size: 10px; color: #cbd5e1; font-weight: 600; margin-top: 2px; }
.strix-acc-list { display: flex; flex-direction: column; gap: 8px; }
.strix-acc-row {
  display: flex; align-items: center; justify-content: space-between; gap: 14px; padding: 12px 14px;
  border-radius: 12px; background: rgba(30,41,59,.45); border: 1px solid rgba(148,163,184,.14);
}
.strix-acc-row strong { display: block; font-size: 14px; color: #f8fafc; }
.strix-acc-row small { display: block; font-size: 12.5px; color: #94a3b8; margin-top: 2px; }
.strix-pill {
  padding: 5px 11px; border-radius: 999px; font: 600 12px/1 system-ui,sans-serif; border: 1px solid transparent; cursor: pointer;
}
.strix-pill.ok { background: rgba(16,185,129,.16); color: #34d399; border-color: rgba(52,211,153,.35); }
.strix-pill.ask { background: rgba(245,158,11,.16); color: #fbbf24; border-color: rgba(251,191,36,.35); }
.strix-pill.off { background: rgba(148,163,184,.12); color: #94a3b8; border-color: rgba(148,163,184,.25); }
.strix-acc-form { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.strix-acc-inp, .strix-acc-sel {
  height: 34px; border-radius: 8px; border: 1px solid rgba(148,163,184,.22); background: #0b1222;
  color: #f8fafc; padding: 0 10px; font-size: 13px;
}
.strix-acc-inp { flex: 1 1 160px; }
.strix-acc-btn {
  height: 34px; padding: 0 13px; border-radius: 8px; border: 1px solid rgba(56,189,248,.45);
  background: rgba(14,165,233,.22); color: #e0f2fe; font: 600 12.5px/1 system-ui,sans-serif; cursor: pointer;
}
.strix-acc-btn:hover { background: rgba(14,165,233,.34); }
#strixStageCard {
  position: fixed; top: 64px; right: 20px; width: min(410px, 92vw); max-height: calc(100vh - 150px);
  z-index: 45; border-radius: 14px; background: rgba(11,18,34,.92); border: 1px solid rgba(103,149,219,.32);
  box-shadow: 0 18px 46px rgba(0,0,0,.55); backdrop-filter: blur(14px); color: #f1f5f9;
  display: flex; flex-direction: column; overflow: hidden;
}
#strixStageCard[hidden] { display: none; }
.strix-stage-head {
  padding: 11px 14px; background: rgba(15,23,42,.85); border-bottom: 1px solid rgba(148,163,184,.16);
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}
.strix-stage-kind {
  font: 700 11px/1 ui-monospace,monospace; text-transform: uppercase; padding: 3px 8px; border-radius: 999px;
  background: rgba(34,211,238,.16); color: #67e8f9;
}
.strix-stage-body {
  padding: 14px; overflow-y: auto; font-size: 13.5px; line-height: 1.5; color: #e2e8f0; white-space: pre-wrap;
}
.strix-stage-body pre {
  margin: 8px 0; padding: 10px; border-radius: 8px; background: #060b16; border: 1px solid rgba(148,163,184,.18);
  font: 12px/1.45 ui-monospace,monospace; overflow-x: auto; white-space: pre;
}
.strix-stage-foot {
  padding: 10px 14px; border-top: 1px solid rgba(148,163,184,.14); display: flex; gap: 8px; flex-wrap: wrap; align-items: center;
}
#strixApprovalToast {
  position: fixed; bottom: 84px; left: 50%; transform: translateX(-50%); z-index: 95;
  width: min(460px, 92vw); padding: 14px 16px; border-radius: 14px; background: #172033;
  border: 1px solid rgba(251,191,36,.48); box-shadow: 0 20px 50px rgba(0,0,0,.6); color: #f8fafc;
}
#strixApprovalToast[hidden] { display: none; }
@media (max-width: 720px) { .strix-acc-shell { grid-template-columns: 1fr; } .strix-acc-side { border-right: 0; border-bottom: 1px solid rgba(148,163,184,.14); flex-direction: row; flex-wrap: wrap; } }
"""

_PIP_ENHANCE_JS = """<script>
(() => {
  const KEY = "strixlive.pip.v1";
  const pip = document.getElementById("pip");
  if (!pip || pip.dataset.pipEnhanced) return;
  pip.dataset.pipEnhanced = "1";
  const selfVideo = document.getElementById("selfCam");

  const RATIOS = [
    { label: "1:1", value: 1 },
    { label: "4:3", value: 4 / 3 },
    { label: "16:9", value: 16 / 9 },
  ];
  const PRESETS = [124, 240, 360];

  const localImg = document.createElement("img");
  localImg.id = "pipLocalCam";
  localImg.alt = "Always-on Logitech C922";
  pip.append(localImg);

  const tools = document.createElement("div");
  tools.id = "pip-tools";
  const localToggleBtn = document.createElement("button");
  localToggleBtn.type = "button";
  localToggleBtn.className = "pip-btn";
  localToggleBtn.title = "Hide always-on C922 preview";
  localToggleBtn.textContent = "C922";
  localToggleBtn.hidden = true;
  const ratioBtn = document.createElement("button");
  ratioBtn.type = "button";
  ratioBtn.className = "pip-btn";
  ratioBtn.title = "Cycle camera aspect ratio";
  ratioBtn.textContent = "1:1";
  const mirrorBtn = document.createElement("button");
  mirrorBtn.type = "button";
  mirrorBtn.className = "pip-btn on";
  mirrorBtn.title = "Mirror camera horizontally";
  mirrorBtn.textContent = "⇄";
  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "pip-btn";
  resetBtn.title = "Reset camera position and size";
  resetBtn.textContent = "↺";
  tools.append(localToggleBtn, ratioBtn, mirrorBtn, resetBtn);

  const grip = document.createElement("div");
  grip.id = "pip-resize";
  grip.title = "Drag to resize camera (hold Shift for free aspect)";
  pip.append(tools, grip);

  let state = null;
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && Number.isFinite(parsed.left) && Number.isFinite(parsed.top) && Number.isFinite(parsed.width)) {
        state = parsed;
      }
    }
  } catch {}

  function ratioIndex() {
    const r = (state && Number(state.ratio)) || 1;
    let best = 0, diff = 99;
    RATIOS.forEach((item, idx) => {
      const d = Math.abs(item.value - r);
      if (d < diff) { diff = d; best = idx; }
    });
    return best;
  }

  function clampState(s) {
    const margin = 12;
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    const w = Math.max(96, Math.min(Math.min(640, vw - margin * 2), Math.round(s.width)));
    const ratio = Number(s.ratio) > 0.2 ? Number(s.ratio) : 1;
    let h = Number.isFinite(s.height) ? Math.round(s.height) : Math.round(w / ratio);
    h = Math.max(72, Math.min(Math.min(640, vh - margin * 2), h));
    const left = Math.max(margin, Math.min(vw - w - margin, Math.round(s.left)));
    const top = Math.max(margin, Math.min(vh - h - margin, Math.round(s.top)));
    return { left, top, width: w, height: h, ratio };
  }

  function render(save = false) {
    if (!state) {
      pip.classList.remove("pip-custom");
      pip.style.left = "";
      pip.style.top = "";
      pip.style.width = "";
      pip.style.height = "";
      ratioBtn.textContent = "1:1";
      if (save) {
        try { localStorage.removeItem(KEY); } catch {}
      }
      return;
    }
    state = clampState(state);
    pip.classList.add("pip-custom");
    pip.style.left = state.left + "px";
    pip.style.top = state.top + "px";
    pip.style.width = state.width + "px";
    pip.style.height = state.height + "px";
    ratioBtn.textContent = RATIOS[ratioIndex()].label;
    if (save) {
      try { localStorage.setItem(KEY, JSON.stringify(state)); } catch {}
    }
  }

  function ensureCustomState() {
    if (state) return state;
    const rect = pip.getBoundingClientRect();
    const w = rect.width > 0 ? rect.width : 124;
    const h = rect.height > 0 ? rect.height : w;
    state = {
      left: rect.width > 0 ? rect.left : (window.innerWidth - w - 32),
      top: rect.height > 0 ? rect.top : (window.innerHeight - h - 30),
      width: w,
      height: h,
      ratio: w / Math.max(1, h),
    };
    return state;
  }

  let drag = null;
  pip.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.target.closest("#pip-tools")) return;
    const isResize = e.target === grip || Boolean(e.target.closest("#pip-resize"));
    const cur = { ...ensureCustomState() };
    drag = {
      mode: isResize ? "resize" : "move",
      id: e.pointerId,
      sx: e.clientX,
      sy: e.clientY,
      base: cur,
      moved: false,
    };
    pip.classList.add("pip-dragging");
    try { pip.setPointerCapture(e.pointerId); } catch {}
    e.preventDefault();
  });

  pip.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.sx;
    const dy = e.clientY - drag.sy;
    if (Math.hypot(dx, dy) > 3) drag.moved = true;
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    if (drag.mode === "move") {
      state = {
        ...drag.base,
        left: drag.base.left + dx,
        top: drag.base.top + dy,
      };
    } else {
      const ratio = drag.base.ratio || 1;
      const maxW = Math.min(640, vw - drag.base.left - 12);
      const maxH = Math.min(640, vh - drag.base.top - 12);
      if (e.shiftKey) {
        const w = Math.max(96, Math.min(maxW, drag.base.width + dx));
        const h = Math.max(72, Math.min(maxH, drag.base.height + dy));
        state = { ...drag.base, width: w, height: h, ratio: w / h };
      } else {
        const delta = Math.abs(dx) >= Math.abs(dy) ? dx : dy * ratio;
        let w = Math.max(96, Math.min(maxW, drag.base.width + delta));
        let h = w / ratio;
        if (h > maxH) { h = maxH; w = h * ratio; }
        state = { ...drag.base, width: w, height: h, ratio };
      }
    }
    render(false);
  });

  function endDrag(e) {
    if (!drag || e.pointerId !== drag.id) return;
    pip.classList.remove("pip-dragging");
    try { pip.releasePointerCapture(e.pointerId); } catch {}
    if (drag.moved) render(true);
    drag = null;
  }
  pip.addEventListener("pointerup", endDrag);
  pip.addEventListener("pointercancel", endDrag);

  pip.addEventListener("dblclick", (e) => {
    if (e.target.closest("#pip-tools") || e.target === grip) return;
    const cur = ensureCustomState();
    const nextW = PRESETS.find((p) => p > cur.width + 20) || PRESETS[0];
    const ratio = cur.ratio || 1;
    const nextH = Math.round(nextW / ratio);
    const dw = nextW - cur.width;
    const dh = nextH - cur.height;
    state = {
      left: cur.left - dw,
      top: cur.top - dh,
      width: nextW,
      height: nextH,
      ratio,
    };
    render(true);
  });

  ratioBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const cur = ensureCustomState();
    const next = RATIOS[(ratioIndex() + 1) % RATIOS.length];
    const nextH = Math.round(cur.width / next.value);
    state = {
      ...cur,
      top: cur.top - (nextH - cur.height),
      height: nextH,
      ratio: next.value,
    };
    render(true);
  });

  resetBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    state = null;
    render(true);
  });

  let localCamActive = false;
  let localCamHidden = false;
  let localStreamOn = false;
  let localRetryTimer = null;
  const AV_KEY = "strixlive.av.v1";
  let avPrefs = { camDeviceId: "", micDeviceId: "", mirror: true };
  try {
    const rawAv = localStorage.getItem(AV_KEY);
    if (rawAv) avPrefs = { ...avPrefs, ...JSON.parse(rawAv) };
  } catch {}
  function saveAvPrefs() {
    try { localStorage.setItem(AV_KEY, JSON.stringify(avPrefs)); } catch {}
  }
  function applyMirror() {
    const on = avPrefs.mirror !== false;
    pip.classList.toggle("pip-mirrored", on);
    pip.classList.toggle("pip-unmirrored", !on);
    mirrorBtn.classList.toggle("on", on);
    const msel = document.getElementById("strix-mirror-select");
    if (msel) msel.value = on ? "on" : "off";
  }
  mirrorBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    avPrefs.mirror = avPrefs.mirror === false;
    saveAvPrefs();
    applyMirror();
  });
  applyMirror();

  if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function" && !navigator.mediaDevices.__strixWrapped) {
    const origGum = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = (constraints) => {
      const next = constraints && typeof constraints === "object" ? { ...constraints } : {};
      if (next.video && avPrefs.camDeviceId) {
        next.video = typeof next.video === "object"
          ? { ...next.video, deviceId: { ideal: avPrefs.camDeviceId } }
          : { deviceId: { ideal: avPrefs.camDeviceId } };
      }
      if (next.audio && avPrefs.micDeviceId) {
        next.audio = typeof next.audio === "object"
          ? { ...next.audio, deviceId: { ideal: avPrefs.micDeviceId } }
          : { deviceId: { ideal: avPrefs.micDeviceId } };
      }
      return origGum(next);
    };
    navigator.mediaDevices.__strixWrapped = true;
  }

  function startLocalStream(force = false) {
    if (localRetryTimer) {
      clearTimeout(localRetryTimer);
      localRetryTimer = null;
    }
    if (localStreamOn && !force) return;
    localStreamOn = true;
    localImg.src = "/v1/local/camera.mjpg?t=" + Date.now();
  }

  function stopLocalStream() {
    if (localRetryTimer) {
      clearTimeout(localRetryTimer);
      localRetryTimer = null;
    }
    localStreamOn = false;
    localImg.removeAttribute("src");
  }

  localImg.addEventListener("error", () => {
    if (!localStreamOn) return;
    localStreamOn = false;
    localImg.removeAttribute("src");
    localRetryTimer = setTimeout(syncLocalCamVisibility, 1500);
  });

  function syncLocalCamVisibility() {
    const inCall = document.body.dataset.scene === "call";
    const browserCamOn = Boolean(selfVideo && selfVideo.srcObject);
    if (localCamActive && inCall && !browserCamOn && !localCamHidden) {
      localImg.style.display = "block";
      if (selfVideo) selfVideo.style.display = "none";
      if (pip.hidden) pip.hidden = false;
      localToggleBtn.hidden = false;
      localToggleBtn.textContent = "C922";
      startLocalStream();
    } else {
      stopLocalStream();
      localImg.style.display = "none";
      if (selfVideo) selfVideo.style.display = "";
      localToggleBtn.hidden = !localCamActive;
      if (localCamActive && localCamHidden && inCall && !browserCamOn && !pip.hidden) {
        pip.hidden = true;
      }
    }
  }

  localToggleBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    localCamHidden = !localCamHidden;
    syncLocalCamVisibility();
  });

  fetch("/v1/local/camera/status")
    .then((r) => (r.ok ? r.json() : null))
    .then((st) => {
      if (st && st.active) {
        localCamActive = true;
        syncLocalCamVisibility();
      }
    })
    .catch(() => {});

  window.addEventListener("beforeunload", stopLocalStream);
  window.addEventListener("resize", () => { if (state) render(false); });
  new MutationObserver(() => {
    syncLocalCamVisibility();
    if (!pip.hidden && state) render(false);
  }).observe(pip, { attributes: true, attributeFilter: ["hidden"] });
  new MutationObserver(() => {
    syncLocalCamVisibility();
  }).observe(document.body, { attributes: true, attributeFilter: ["data-scene"] });
  if (selfVideo) {
    let lastBrowserCam = Boolean(selfVideo.srcObject);
    const onSelfCamChange = () => {
      const nowOn = Boolean(selfVideo.srcObject);
      if (nowOn !== lastBrowserCam) {
        lastBrowserCam = nowOn;
        fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ browser_cam_active: nowOn }),
        }).catch(() => {});
      }
      syncLocalCamVisibility();
    };
    new MutationObserver(onSelfCamChange).observe(selfVideo, {
      attributes: true,
      attributeFilter: ["srcObject"],
    });
    selfVideo.addEventListener("loadedmetadata", onSelfCamChange);
    selfVideo.addEventListener("emptied", onSelfCamChange);
  }
  const bCamBtn = document.getElementById("bCam");
  if (bCamBtn) {
    bCamBtn.addEventListener("click", () => {
      if (localCamActive) localCamHidden = false;
      setTimeout(syncLocalCamVisibility, 180);
    });
  }

  /* ---- ENGINE Tab Stack & AV Sources Injection ---- */
  function escHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function isEngineTabOpen() {
    const btn = document.querySelector('#tabs [data-tab="engine"]');
    return Boolean(document.body.classList.contains("drawer") && btn && btn.classList.contains("on"));
  }

  async function refreshStackAndAv() {
    const wrap = document.getElementById("strix-stack-wrap");
    if (!wrap) return;
    try {
      const [hRes, avRes] = await Promise.all([
        fetch("/health").then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetch("/v1/local/av/sources").then((r) => (r.ok ? r.json() : null)).catch(() => null),
      ]);
      const kv = document.getElementById("strix-stack-kv");
      if (kv && hRes && hRes.stack) {
        const s = hRes.stack;
        const latInfo = hRes.latency || {};
        const latParts = [];
        if (latInfo.first_audio_ms != null) latParts.push(`turn ${Math.round(latInfo.first_audio_ms)} ms`);
        if (latInfo.tts_ms != null) latParts.push(`tts ${Math.round(latInfo.tts_ms)} ms`);
        if (latInfo.chunk_ms != null) latParts.push(`chunk ${Math.round(latInfo.chunk_ms)} ms`);
        const toolsLabel = s.tools || (hRes.tools ? `${hRes.tools.total ?? hRes.tools.builtin ?? 0} tools` : "");
        const mcpLabel = s.mcp || (hRes.tools && Array.isArray(hRes.tools.mcp_servers)
          ? (hRes.tools.mcp_servers.filter((m) => m.connected).map((m) => `${m.name} (${m.tools})`).join(", ") || "None configured")
          : "");
        const order = [
          ["Host", s.host || hRes.hostname],
          ["Latency", latParts.join(" · ") || "waiting for turn"],
          ["Face", s.face],
          ["Voice", s.voice],
          ["Ears", s.ears],
          ["Mind", s.mind],
          ["Memory", s.memory],
          ["Motion", s.motion],
          ["Portrait Gen", s.portrait_gen],
          ["Camera", s.camera],
          ["Mic", s.mic],
          ["Tools", toolsLabel],
          ["MCP", mcpLabel],
        ].filter(([, v]) => v);
        kv.innerHTML = order.map(([k, v]) => `<dt>${escHtml(k)}</dt><dd>${escHtml(v)}</dd>`).join("");
      }
      let brDevs = [];
      if (navigator.mediaDevices && typeof navigator.mediaDevices.enumerateDevices === "function") {
        try { brDevs = await navigator.mediaDevices.enumerateDevices(); } catch {}
      }
      const brCams = brDevs.filter((d) => d.kind === "videoinput");
      const brMics = brDevs.filter((d) => d.kind === "audioinput");

      const camSel = document.getElementById("strix-cam-select");
      if (camSel && avRes) {
        const opts = ['<option value="off">Off</option>'];
        (avRes.cameras || []).forEach((c) => {
          opts.push(`<option value="host:${escHtml(c.id)}">Host · ${escHtml(c.label)}</option>`);
        });
        opts.push('<option value="browser:default">Browser · Default camera</option>');
        brCams.forEach((d, idx) => {
          if (!d.deviceId) return;
          opts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Camera " + (idx + 1)))}</option>`);
        });
        camSel.innerHTML = opts.join("");
        const browserCamOn = Boolean(selfVideo && selfVideo.srcObject);
        if (browserCamOn) {
          camSel.value = avPrefs.camDeviceId ? `browser:${avPrefs.camDeviceId}` : "browser:default";
        } else if (avRes.active_camera) {
          camSel.value = `host:${avRes.active_camera}`;
        } else {
          camSel.value = "off";
        }
      }

      const micSel = document.getElementById("strix-mic-select");
      if (micSel && avRes) {
        const mopts = ['<option value="browser:default">Browser · Default mic</option>'];
        brMics.forEach((d, idx) => {
          if (!d.deviceId) return;
          mopts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Microphone " + (idx + 1)))}</option>`);
        });
        (avRes.mics || []).forEach((m) => {
          mopts.push(`<option value="host:${escHtml(m.id)}">Host · ${escHtml(m.label)}</option>`);
        });
        micSel.innerHTML = mopts.join("");
        if (avRes.active_mic) {
          micSel.value = `host:${avRes.active_mic}`;
        } else if (avPrefs.micDeviceId) {
          micSel.value = `browser:${avPrefs.micDeviceId}`;
        } else {
          micSel.value = "browser:default";
        }
      }

      const visSel = document.getElementById("strix-vision-select");
      if (visSel && avRes && avRes.vision_source) {
        visSel.value = avRes.vision_source;
      }
      const mirSel = document.getElementById("strix-mirror-select");
      if (mirSel) {
        mirSel.value = avPrefs.mirror === false ? "off" : "on";
      }
    } catch {}
  }

  let stackTimer = null;
  function ensureEngineStackUi() {
    if (!isEngineTabOpen()) return;
    const pane = document.getElementById("pane");
    if (!pane || document.getElementById("strix-stack-wrap")) return;

    const wrap = document.createElement("div");
    wrap.id = "strix-stack-wrap";
    wrap.innerHTML = `
      <p class="cap">Stack</p>
      <dl class="kv" id="strix-stack-kv"><dt>Status</dt><dd>Loading…</dd></dl>
      <div class="strix-cap-row"><p class="cap">AV Sources</p><button type="button" class="pip-btn" id="strix-av-refresh">Refresh</button></div>
      <div class="strix-av-grid">
        <div class="strix-av-row"><label for="strix-cam-select">Video feed</label><select id="strix-cam-select" class="strix-av-select"></select></div>
        <div class="strix-av-row"><label for="strix-mic-select">Mic feed</label><select id="strix-mic-select" class="strix-av-select"></select></div>
        <div class="strix-av-row"><label for="strix-vision-select">AI Vision</label>
          <select id="strix-vision-select" class="strix-av-select">
            <option value="auto">Auto (active camera)</option>
            <option value="host">Host camera (/dev/video*)</option>
            <option value="browser">Browser camera</option>
          </select>
        </div>
        <div class="strix-av-row"><label for="strix-mirror-select">Mirror</label>
          <select id="strix-mirror-select" class="strix-av-select">
            <option value="on">Mirrored (self-view)</option>
            <option value="off">Normal (unmirrored)</option>
          </select>
        </div>
        <div class="strix-av-row"><label for="strix-vref-file">Voice Ref (.wav)</label>
          <input id="strix-vref-file" type="file" accept=".wav,audio/wav" class="strix-av-select" />
        </div>
      </div>`;

    const note = Array.from(pane.children).find((el) => el.tagName === "P" && el.classList.contains("note"));
    if (note) pane.insertBefore(wrap, note);
    else pane.append(wrap);

    const camSel = wrap.querySelector("#strix-cam-select");
    const micSel = wrap.querySelector("#strix-mic-select");
    const visSel = wrap.querySelector("#strix-vision-select");
    const mirSel = wrap.querySelector("#strix-mirror-select");
    const refBtn = wrap.querySelector("#strix-av-refresh");

    if (mirSel) {
      mirSel.value = avPrefs.mirror === false ? "off" : "on";
      mirSel.addEventListener("change", () => {
        avPrefs.mirror = mirSel.value !== "off";
        saveAvPrefs();
        applyMirror();
      });
    }

    refBtn.addEventListener("click", () => { refreshStackAndAv(); });

    const vrefInp = wrap.querySelector("#strix-vref-file");
    if (vrefInp) {
      vrefInp.addEventListener("change", async () => {
        const f = vrefInp.files && vrefInp.files[0];
        if (!f) return;
        const buf = await f.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let bin = "";
        for (let i = 0; i < bytes.length; i += 0x8000) {
          bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        }
        const h = await fetch("/health").then((r) => r.json()).catch(() => ({}));
        const ent = (h && h.entity) || "default";
        await fetch("/v1/live/voice_ref", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entity: ent, wav_b64: btoa(bin) }),
        }).catch(() => {});
        vrefInp.value = "";
        setTimeout(refreshStackAndAv, 200);
      });
    }

    camSel.addEventListener("change", async () => {
      const val = camSel.value || "off";
      const browserCamOn = Boolean(selfVideo && selfVideo.srcObject);
      if (val === "off") {
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ camera: "off", browser_cam_active: false }),
        }).catch(() => {});
        localCamActive = false;
        stopLocalStream();
        if (browserCamOn && bCamBtn) bCamBtn.click();
        syncLocalCamVisibility();
      } else if (val.startsWith("host:")) {
        const dev = val.slice(5);
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ camera: dev, vision_source: "host", browser_cam_active: false }),
        }).catch(() => {});
        if (browserCamOn && bCamBtn) bCamBtn.click();
        localCamActive = true;
        localCamHidden = false;
        syncLocalCamVisibility();
        startLocalStream(true);
      } else if (val.startsWith("browser:")) {
        const devId = val.slice(8);
        avPrefs.camDeviceId = devId === "default" ? "" : devId;
        saveAvPrefs();
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ vision_source: "browser", browser_cam_active: true }),
        }).catch(() => {});
        stopLocalStream();
        if (bCamBtn) {
          if (browserCamOn) {
            bCamBtn.click();
            setTimeout(() => bCamBtn.click(), 260);
          } else {
            bCamBtn.click();
          }
        }
      }
      setTimeout(refreshStackAndAv, 200);
    });

    micSel.addEventListener("change", async () => {
      const val = micSel.value || "browser:default";
      const bMicBtn = document.getElementById("bMic");
      if (val.startsWith("host:")) {
        const dev = val.slice(5);
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mic: dev }),
        }).catch(() => {});
        if (bMicBtn && bMicBtn.classList.contains("on")) bMicBtn.click();
      } else {
        const devId = val.slice(8);
        avPrefs.micDeviceId = devId === "default" ? "" : devId;
        saveAvPrefs();
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mic: "off" }),
        }).catch(() => {});
        if (bMicBtn && bMicBtn.classList.contains("on")) {
          bMicBtn.click();
          setTimeout(() => bMicBtn.click(), 260);
        }
      }
      setTimeout(refreshStackAndAv, 200);
    });

    visSel.addEventListener("change", async () => {
      await fetch("/v1/local/av/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ vision_source: visSel.value }),
      }).catch(() => {});
      setTimeout(refreshStackAndAv, 150);
    });

    refreshStackAndAv();
  }

  const paneEl = document.getElementById("pane");
  if (paneEl) {
    new MutationObserver(() => {
      if (isEngineTabOpen() && !document.getElementById("strix-stack-wrap")) {
        ensureEngineStackUi();
      }
    }).observe(paneEl, { childList: true });
  }
  const tabsEl = document.getElementById("tabs");
  if (tabsEl) {
    tabsEl.addEventListener("click", () => setTimeout(ensureEngineStackUi, 30));
  }
  ["gear", "bMore"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("click", () => setTimeout(ensureEngineStackUi, 40));
  });
  new MutationObserver(() => {
    if (isEngineTabOpen()) {
      ensureEngineStackUi();
      if (!stackTimer) stackTimer = setInterval(() => { if (isEngineTabOpen()) refreshStackAndAv(); }, 4000);
    } else if (stackTimer) {
      clearInterval(stackTimer);
      stackTimer = null;
    }
  }).observe(document.body, { attributes: true, attributeFilter: ["class"] });

  /* ---- Top-bar Hostname + Real-Time Latency Pill ---- */
  const topRight = document.getElementById("topRight");
  let telPill = document.getElementById("strixTelemetryPill");
  if (topRight && !telPill) {
    telPill = document.createElement("div");
    telPill.id = "strixTelemetryPill";
    telPill.innerHTML = '<i class="dot"></i><span>strix · --</span>';
    topRight.insertBefore(telPill, topRight.firstChild);
  }
  async function updateTelemetryPill() {
    if (!telPill || document.hidden) return;
    try {
      const r = await fetch("/health");
      if (!r.ok) return;
      const h = await r.json();
      const host = h.hostname || (h.stack && String(h.stack.host || "").split(" ")[0]) || "strix";
      const lat = h.latency || {};
      const ms = lat.first_audio_ms != null ? `${Math.round(lat.first_audio_ms)} ms` : (lat.chunk_ms != null ? `${Math.round(lat.chunk_ms)} ms chunk` : "ready");
      const span = telPill.querySelector("span");
      if (span) span.textContent = `${host} · ${ms}`;
      telPill.title = `Host: ${host} | Turn 1st audio: ${lat.first_audio_ms ?? "-"} ms | TTS: ${lat.tts_ms ?? "-"} ms | Video chunk: ${lat.chunk_ms ?? "-"} ms`;
    } catch {}
  }
  if (telPill) {
    updateTelemetryPill();
    setInterval(updateTelemetryPill, 3000);
  }

  /* ---- MEMORY Tab + MOTION v2 Studio Controls ---- */
  function activeSlugFromDom() {
    const h = document.getElementById("tag");
    const txt = (h && h.textContent) || "";
    const slug = txt.split("·")[0].trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "");
    return slug || "";
  }

  function ensureMemoryTabButton() {
    const tabs = document.getElementById("tabs");
    if (!tabs) return null;
    let btn = tabs.querySelector('[data-tab="memory"]');
    if (!btn) {
      btn = document.createElement("button");
      btn.dataset.tab = "memory";
      btn.textContent = "Memory";
      const mindBtn = tabs.querySelector('[data-tab="mind"]');
      if (mindBtn && mindBtn.nextSibling) tabs.insertBefore(btn, mindBtn.nextSibling);
      else tabs.append(btn);
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        tabs.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("on", b === btn));
        renderMemoryTab();
      });
    }
    btn.hidden = document.body.dataset.scene !== "call";
    return btn;
  }

  function isMemoryTabOpen() {
    const btn = document.querySelector('#tabs [data-tab="memory"]');
    return Boolean(document.body.classList.contains("drawer") && btn && btn.classList.contains("on"));
  }

  function isMotionTabOpen() {
    const btn = document.querySelector('#tabs [data-tab="motion"]');
    return Boolean(document.body.classList.contains("drawer") && btn && btn.classList.contains("on"));
  }

  let memSearchTimer = null;
  let memLastQuery = "";
  let memLastCat = "all";

  async function renderMemoryTab(query = memLastQuery) {
    if (!isMemoryTabOpen()) return;
    const pane = document.getElementById("pane");
    if (!pane) return;
    memLastQuery = query;
    let wrap = document.getElementById("strix-mem-wrap");
    if (!wrap) {
      pane.innerHTML = '<div id="strix-mem-wrap"><p class="note">Loading memories…</p></div>';
      wrap = document.getElementById("strix-mem-wrap");
    }
    try {
      const h = await fetch("/health").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
      const ent = encodeURIComponent(h.entity || activeSlugFromDom() || "default");
      const q = encodeURIComponent(query || "");
      const ov = await fetch(`/v1/memory/overview?entity=${ent}&q=${q}`).then((r) => r.json());
      const st = ov.settings || {};
      const emb = ov.embedder || {};
      const items = (ov.items || []).filter((it) => {
        if (memLastCat === "all") return true;
        if (memLastCat === "avatar") return it.scope && it.scope !== "shared";
        return it.category === memLastCat;
      });
      const episodes = ov.episodes || [];
      const privOn = Boolean(st.session_private);
      const autoOn = st.auto_memory_enabled !== false;

      wrap.innerHTML = `
        <div class="strix-cap-row"><p class="cap">Memory</p><span class="strix-mem-badge">${escHtml(emb.enabled ? `${emb.model} ${emb.dim || 768}d` : "FTS5")}</span></div>
        <div class="strix-mem-bar">
          <button type="button" class="pip-btn ${privOn ? "on" : ""}" id="strix-mem-priv">${privOn ? "Private call: ON" : "Don't remember call"}</button>
          <button type="button" class="pip-btn ${autoOn ? "on" : ""}" id="strix-mem-auto">${autoOn ? "Auto-learn: ON" : "Auto-learn: OFF"}</button>
          <button type="button" class="pip-btn" id="strix-mem-sum">Summarize now</button>
        </div>
        <input id="strix-mem-q" class="strix-mem-search" placeholder="Semantic + FTS search memories & past calls…" value="${escHtml(memLastQuery)}" />
        <div class="strix-mem-bar">
          ${[["all", "All"], ["personal", "About me"], ["preference", "Prefs"], ["person_place", "People & places"], ["project", "Projects"], ["avatar", "Shared w/ avatar"]].map(([k, lbl]) =>
            `<button type="button" class="pip-btn ${memLastCat === k ? "on" : ""}" data-mcat="${k}">${lbl}</button>`
          ).join("")}
        </div>
        <div class="strix-av-grid" style="margin-bottom:14px">
          <input id="strix-mem-new-k" class="strix-av-select" style="height:32px" placeholder="Fact key (e.g. favorite_drink)" />
          <input id="strix-mem-new-v" class="strix-av-select" style="height:32px" placeholder="Fact value" />
          <div class="strix-mem-bar" style="margin:0">
            <select id="strix-mem-new-s" class="strix-av-select" style="width:auto;height:30px"><option value="shared">Shared (all avatars)</option><option value="avatar">Avatar-only</option></select>
            <button type="button" class="pip-btn on" id="strix-mem-add" style="height:30px;padding:0 12px">Save fact</button>
          </div>
        </div>
        <p class="cap">Saved Facts (${items.length})</p>
        ${items.length ? items.map((it) => `
          <div class="strix-mem-item" data-fid="${it.id}">
            <div class="strix-mem-head"><strong>${escHtml(it.key)}</strong><div class="strix-mem-actions">
              <button type="button" class="pip-btn" data-fedit="${it.id}" data-fkey="${escHtml(it.key)}" data-fval="${escHtml(it.value)}">Edit</button>
              <button type="button" class="pip-btn" data-fdel="${it.id}">Del</button>
            </div></div>
            <div class="strix-mem-val">${escHtml(it.value)}</div>
            <div class="strix-mem-meta">${escHtml(it.category)} · ${escHtml(it.scope)} · ${escHtml(it.age || "")}</div>
          </div>`).join("") : '<p class="note">No matching facts yet.</p>'}
        <p class="cap" style="margin-top:16px">Our Conversations (${episodes.length})</p>
        ${episodes.length ? episodes.map((ep) => `
          <div class="strix-mem-item" data-eid="${ep.id}">
            <div class="strix-mem-head"><strong>${escHtml((ep.started_at || "").slice(0, 10))} · ${escHtml(ep.age || "")}</strong>
              <button type="button" class="pip-btn" data-edel="${ep.id}">Del</button>
            </div>
            <div class="strix-mem-val">${escHtml(ep.summary)}</div>
            ${ep.open_loops ? `<div class="strix-mem-meta">Open loop: ${escHtml(ep.open_loops)}</div>` : ""}
          </div>`).join("") : '<p class="note">No saved conversation summaries yet.</p>'}
      `;

      const qInput = wrap.querySelector("#strix-mem-q");
      if (qInput) {
        qInput.addEventListener("input", () => {
          clearTimeout(memSearchTimer);
          memSearchTimer = setTimeout(() => renderMemoryTab(qInput.value), 240);
        });
      }
      wrap.querySelectorAll("[data-mcat]").forEach((b) => b.addEventListener("click", () => {
        memLastCat = b.dataset.mcat || "all";
        renderMemoryTab(memLastQuery);
      }));
      wrap.querySelector("#strix-mem-priv")?.addEventListener("click", async () => {
        await fetch("/v1/memory/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_private: !privOn }) });
        renderMemoryTab(memLastQuery);
      });
      wrap.querySelector("#strix-mem-auto")?.addEventListener("click", async () => {
        await fetch("/v1/memory/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ auto_memory_enabled: !autoOn }) });
        renderMemoryTab(memLastQuery);
      });
      wrap.querySelector("#strix-mem-sum")?.addEventListener("click", async () => {
        await fetch("/v1/memory/episodes/summarize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({}) });
        renderMemoryTab(memLastQuery);
      });
      wrap.querySelector("#strix-mem-add")?.addEventListener("click", async () => {
        const k = (wrap.querySelector("#strix-mem-new-k")?.value || "").trim();
        const v = (wrap.querySelector("#strix-mem-new-v")?.value || "").trim();
        const sc = wrap.querySelector("#strix-mem-new-s")?.value || "shared";
        if (!k || !v) return;
        await fetch("/v1/memory/facts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: k, value: v, scope: sc }) });
        renderMemoryTab(memLastQuery);
      });
      wrap.querySelectorAll("[data-fdel]").forEach((b) => b.addEventListener("click", async () => {
        await fetch("/v1/memory/facts/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: Number(b.dataset.fdel) }) });
        renderMemoryTab(memLastQuery);
      }));
      wrap.querySelectorAll("[data-fedit]").forEach((b) => b.addEventListener("click", async () => {
        const nextVal = window.prompt(`Update "${b.dataset.fkey}":`, b.dataset.fval || "");
        if (nextVal == null || !nextVal.trim()) return;
        await fetch("/v1/memory/facts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: b.dataset.fkey, value: nextVal.trim() }) });
        renderMemoryTab(memLastQuery);
      }));
      wrap.querySelectorAll("[data-edel]").forEach((b) => b.addEventListener("click", async () => {
        await fetch("/v1/memory/episodes/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: Number(b.dataset.edel) }) });
        renderMemoryTab(memLastQuery);
      }));
    } catch {}
  }

  async function ensureMotionV2Ui(focusClip = "") {
    if (!isMotionTabOpen()) return;
    const pane = document.getElementById("pane");
    if (!pane || document.getElementById("strix-mv2-wrap")) return;
    const wrap = document.createElement("div");
    wrap.id = "strix-mv2-wrap";
    wrap.className = "strix-mv2-box";
    wrap.innerHTML = `<p class="cap">Motion Forge v2 (LivePortrait)</p><p class="note">Loading studio v2…</p>`;
    pane.append(wrap);
    try {
      const h = await fetch("/health").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
      const ent = encodeURIComponent(h.entity || activeSlugFromDom() || "default");
      const st = await fetch(`/v1/motion/v2/status?entity=${ent}`).then((r) => r.json());
      const perfs = st.performances || [];
      const clips = st.clips || [];
      const clipChoices = ["wink", "nod", "head-shake", "smile", "laugh", "idle-warm", "idle-breath", "idle-curious", "idle-think", "idle-smug", "idle-amped"];
      wrap.innerHTML = `
        <p class="cap">Motion Forge v2 (${st.liveportrait_ready ? "LivePortrait Ready" : "LivePortrait Offline"})</p>
        <div class="strix-av-grid">
          <div class="strix-av-row"><label>Renderer</label><select id="mv2-renderer" class="strix-av-select">
            <option value="liveportrait" ${st.liveportrait_ready ? "selected" : ""}>LivePortrait (Performance)</option>
            <option value="ltx">LTX-Video (Prompt I2V)</option>
          </select></div>
          <div class="strix-av-row"><label for="mv2-clip">Clip</label><select id="mv2-clip" class="strix-av-select">
            ${clipChoices.map((c) => `<option value="${c}">${c}</option>`).join("")}
          </select></div>
          <div class="strix-av-row"><label for="mv2-perf">Driving</label><select id="mv2-perf" class="strix-av-select">
            ${perfs.length ? perfs.map((p) => `<option value="${escHtml(p.id)}">${escHtml(p.category)} · ${escHtml(p.title || p.id)}</option>`).join("") : '<option value="">Default bundled performance</option>'}
          </select></div>
          <div class="strix-av-row"><label for="mv2-mult">Intensity</label><input id="mv2-mult" type="range" min="0.4" max="1.6" step="0.1" value="1.0" style="width:100%" /></div>
        </div>
        <div class="strix-mem-bar">
          <button type="button" class="pip-btn on" id="mv2-render">Render Clip</button>
          <button type="button" class="pip-btn" id="mv2-rollback">Rollback LTX</button>
          <span class="strix-mem-badge" id="mv2-status">${clips.length} clips · ${perfs.length} performances</span>
        </div>
        <div class="strix-av-row strix-take"><label for="mv2-variant">Compare</label>
          <select id="mv2-variant" class="strix-av-select"></select>
          <button type="button" class="pip-btn" id="mv2-use" disabled>Use take</button>
        </div>
        <div class="strix-mv2-compare" id="mv2-compare"></div>
      `;

      const clip = wrap.querySelector("#mv2-clip");
      const compare = wrap.querySelector("#mv2-variant");
      const use = wrap.querySelector("#mv2-use");
      const badge = wrap.querySelector("#mv2-status");
      if (clipChoices.includes(focusClip)) clip.value = focusClip;

      function updateCompare() {
        const cid = clip.value;
        const info = clips.find((c) => c.id === cid) || {};
        const comp = wrap.querySelector("#mv2-compare");
        const variant = compare.value;
        use.disabled = true;
        badge.textContent = clips.length + " clips · " + perfs.length + " performances";
        const ts = Date.now();
        const video = (id, kind, label) => {
          const params = new URLSearchParams({ entity: st.entity, clip: id, kind, t: ts });
          return `<div class="strix-mv2-card">
            <video muted playsinline preload="auto" src="/v1/motion/v2/preview?${params}"></video>
            <small>${escHtml(label)}</small></div>`;
        };
        const current = info.id
          ? video(cid, "active", "Active · " + (info.variant || info.renderer || "ltx"))
          : '<small>No active clip</small>';
        // Each saved take is already addressable by its clip__variant basename.
        const other = variant ? video(cid + "__" + variant, "active", variant)
          : info.has_rollback ? video(cid, "rollback", "Previous LTX") : "";
        comp.innerHTML = current + other;
        const pair = Array.from(comp.querySelectorAll("video"));
        function replay() {
          if (!comp.contains(pair[0])) return;
          for (const v of pair) {
            v.currentTime = 0;
            v.play().catch(() => {});
          }
        }
        // Restart together even if the resting frames occur at different times.
        for (const v of pair) {
          v.addEventListener("loadeddata", () => {
            if (!comp.contains(v) || !pair.every((p) => p.readyState >= 2)) return;
            use.disabled = !variant || variant === info.variant;
            replay();
          }, { once: true });
          v.addEventListener("ended", () => { if (pair.every((p) => p.ended)) replay(); });
          v.addEventListener("error", () => {
            if (!comp.contains(v)) return;
            use.disabled = true;
            badge.textContent = "Preview unavailable";
          });
        }
      }
      function loadTakes() {
        const info = clips.find((c) => c.id === clip.value) || {};
        // Default the driver to the selected gesture. A saved preview never rerenders it.
        const performance = perfs.find((p) => p.clip_id === clip.value);
        if (performance) wrap.querySelector("#mv2-perf").value = performance.id;
        const items = (info.variants || []).filter((v) => v.variant !== info.variant);
        compare.replaceChildren(new Option(info.has_rollback ? "Previous LTX" : "Choose a saved take", ""));
        for (const item of items) compare.add(new Option(item.variant, item.variant));
        compare.disabled = !items.length;
        wrap.querySelector("#mv2-rollback").disabled = !info.has_rollback;
        updateCompare();
      }
      clip.addEventListener("change", loadTakes);
      compare.addEventListener("change", updateCompare);
      use.addEventListener("click", async () => {
        const cid = clip.value;
        const variant = compare.value;
        if (!variant || use.disabled) return;
        const controls = Array.from(wrap.querySelectorAll("button,select,input")).filter((c) => !c.disabled);
        controls.forEach((c) => { c.disabled = true; });
        badge.textContent = "Switching…";
        const res = await fetch("/v1/motion/v2/select_variant", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entity: st.entity, clip_id: cid, variant }),
        }).then((r) => r.json()).catch((e) => ({ ok: false, error: String(e) }));
        if (!res.ok) {
          badge.textContent = res.error || "Could not switch take";
          controls.forEach((c) => { c.disabled = false; });
        } else if (wrap.isConnected) {
          wrap.remove();
          ensureMotionV2Ui(cid);
        }
      });
      loadTakes();
      wrap.querySelector("#mv2-render")?.addEventListener("click", async () => {
        const badge = wrap.querySelector("#mv2-status");
        if (badge) badge.textContent = "Rendering…";
        const res = await fetch("/v1/motion/v2/render", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            entity: st.entity,
            clip_id: wrap.querySelector("#mv2-clip")?.value || "wink",
            renderer: wrap.querySelector("#mv2-renderer")?.value || "liveportrait",
            performance_id: wrap.querySelector("#mv2-perf")?.value || "",
            driving_multiplier: Number(wrap.querySelector("#mv2-mult")?.value || 1.0),
          }),
        }).then((r) => r.json()).catch((e) => ({ ok: false, error: String(e) }));
        if (badge) badge.textContent = res.ok ? `Rendered ${res.frames}f (${res.elapsed_s}s)` : `Error: ${res.error || "failed"}`;
        if (res.ok) {
          wrap.remove();
          ensureMotionV2Ui(clip.value);
        }
      });
      wrap.querySelector("#mv2-rollback")?.addEventListener("click", async () => {
        const cid = wrap.querySelector("#mv2-clip")?.value || "wink";
        const res = await fetch("/v1/motion/v2/rollback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entity: st.entity, clip_id: cid }),
        }).then((r) => r.json()).catch(() => ({ ok: false }));
        const badge = wrap.querySelector("#mv2-status");
        if (badge) badge.textContent = res.ok ? `Rolled back ${cid}` : `No LTX rollback for ${cid}`;
        if (res.ok && wrap.isConnected) { wrap.remove(); ensureMotionV2Ui(cid); }
      });
    } catch {}
  }

  ensureMemoryTabButton();
  if (paneEl) {
    new MutationObserver(() => {
      ensureMemoryTabButton();
      if (isMemoryTabOpen() && !document.getElementById("strix-mem-wrap")) renderMemoryTab();
      if (isMotionTabOpen() && !document.getElementById("strix-mv2-wrap")) ensureMotionV2Ui();
    }).observe(paneEl, { childList: true });
  }
  new MutationObserver(() => { ensureMemoryTabButton(); }).observe(document.body, { attributes: true, attributeFilter: ["data-scene", "class"] });
  if (tabsEl) {
    tabsEl.addEventListener("click", () => setTimeout(() => {
      ensureMemoryTabButton();
      if (isMemoryTabOpen()) renderMemoryTab();
      if (isMotionTabOpen()) ensureMotionV2Ui();
    }, 35));
  }

  if (!pip.hidden && state) render(false);

  /* ---- Access & Capabilities UI, Stage Narration Card & Interactive Approvals ---- */
  if (topRight && !document.getElementById("strixAccessBtn")) {
    const stageBtn = document.createElement("button");
    stageBtn.id = "strixStageBtn";
    stageBtn.type = "button";
    stageBtn.textContent = "Stage";
    stageBtn.title = "Toggle Plain-English Narration & Tutor Stage Card";
    const accBtn = document.createElement("button");
    accBtn.id = "strixAccessBtn";
    accBtn.type = "button";
    accBtn.textContent = "Access";
    accBtn.title = "Permissions, Shared Folders, Web Search, MCP, Tutor & Coding Agents";
    topRight.insertBefore(stageBtn, telPill ? telPill.nextSibling : topRight.firstChild);
    topRight.insertBefore(accBtn, stageBtn.nextSibling);
  }

  let accModal = document.getElementById("strixAccessModal");
  if (!accModal) {
    accModal = document.createElement("div");
    accModal.id = "strixAccessModal";
    accModal.hidden = true;
    accModal.innerHTML = `<div class="strix-acc-shell" role="dialog" aria-label="StrixLive Access and Capabilities">
      <div class="strix-acc-side">
        <input class="strix-acc-search" id="strixAccSearch" placeholder="Search capabilities...">
        <button class="strix-acc-nav on" data-acc-tab="permissions">Permissions</button>
        <button class="strix-acc-nav" data-acc-tab="folders">Shared Folders</button>
        <button class="strix-acc-nav" data-acc-tab="search">Web Search &amp; MCP</button>
        <button class="strix-acc-nav" data-acc-tab="tutor">Tutor Mode</button>
        <button class="strix-acc-nav" data-acc-tab="agents">Coding Agents</button>
        <button class="strix-acc-nav" data-acc-tab="voice">Voice &amp; Narration</button>
      </div>
      <div class="strix-acc-main" id="strixAccMain"></div>
    </div>`;
    document.body.append(accModal);
  }

  let stageCard = document.getElementById("strixStageCard");
  if (!stageCard) {
    stageCard = document.createElement("aside");
    stageCard.id = "strixStageCard";
    stageCard.hidden = true;
    stageCard.innerHTML = `<div class="strix-stage-head">
      <span class="strix-stage-kind" id="strixStageKind">NOTE</span>
      <strong id="strixStageTitle" style="flex:1;font-size:13.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">Stage Card</strong>
      <button type="button" class="strix-acc-close" id="strixStageClose" title="Hide card">&times;</button>
    </div>
    <div class="strix-stage-body" id="strixStageBody"></div>
    <div class="strix-stage-foot" id="strixStageFoot"></div>`;
    document.body.append(stageCard);
  }

  let aprToast = document.getElementById("strixApprovalToast");
  if (!aprToast) {
    aprToast = document.createElement("div");
    aprToast.id = "strixApprovalToast";
    aprToast.hidden = true;
    document.body.append(aprToast);
  }

  let curAccTab = "permissions";
  let accFilter = "";
  let capCache = null;

  function ringSvg(enabled, total) {
    const r = 27;
    const c = 2 * Math.PI * r;
    const pct = total > 0 ? Math.max(0, Math.min(1, enabled / total)) : 0;
    const off = c * (1 - pct);
    return `<div class="strix-ring">
      <svg width="68" height="68" viewBox="0 0 68 68">
        <circle cx="34" cy="34" r="${r}" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="6"></circle>
        <circle cx="34" cy="34" r="${r}" fill="none" stroke="#10b981" stroke-width="6" stroke-linecap="round"
          stroke-dasharray="${c.toFixed(1)}" stroke-dashoffset="${off.toFixed(1)}"></circle>
      </svg>
      <div class="strix-ring-txt">${enabled}/${total}<small>Enabled</small></div>
    </div>`;
  }

  function pillClass(val) {
    if (val === true || val === "enabled" || val === "allow" || val === "index") return "ok";
    if (val === "ask" || val === "read_only") return "ask";
    return "off";
  }

  function filterMatch(text) {
    if (!accFilter) return true;
    return String(text || "").toLowerCase().includes(accFilter);
  }

  async function postCaps(patch) {
    const r = await fetch("/v1/capabilities", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (r.ok) capCache = await r.json();
    await renderAccessModal();
  }

  async function renderAccessModal() {
    const main = document.getElementById("strixAccMain");
    if (!main) return;
    if (!capCache) {
      capCache = await fetch("/v1/capabilities").then((r) => (r.ok ? r.json() : null)).catch(() => null);
    }
    const caps = capCache || { enabled_count: 0, total_count: 6, permissions: {}, search_providers: {}, shared_folders: [], mcp_policies: {}, narration: {}, keys: {}, mcp: { servers: [] } };
    const perms = caps.permissions || {};
    const searchP = caps.search_providers || {};
    const keys = caps.keys || {};
    const titles = {
      permissions: "Permissions",
      folders: "Shared Folders & Project RAG",
      search: "Web Search & MCP Hub",
      tutor: "Tutor Mode (Any Subject)",
      agents: "Coding-Agent Worktree Dispatcher",
      voice: "Voice Control & Plain-English Narration",
    };

    let bodyHtml = `<div class="strix-acc-top"><h2>${escHtml(titles[curAccTab] || "Access")}</h2><button type="button" class="strix-acc-close" id="strixAccCloseBtn">&times;</button></div>`;
    bodyHtml += `<div class="strix-acc-hero"><div><h3>Control what StrixLive can see and do</h3><p>Enable local knowledge folders, live multi-engine search, computer use, tutor slides, and isolated worktree coding agents. Destructive actions prompt for approval.</p></div>${ringSvg(caps.enabled_count || 0, caps.total_count || 6)}</div>`;

    if (curAccTab === "permissions") {
      const boolRows = [
        ["web_search", "Web Search", "Allow live lookup across Brave, Exa, Tavily, Serper & fallback search"],
        ["local_files", "Shared Folders & Files", "Read and index approved folders while keeping secrets and *tax* blocked"],
        ["camera_vision", "Camera Vision", "Attach USB webcam or browser frames only on visual questions"],
        ["memory", "Persistent Memory", "Save and recall user facts, project progress, and episodic summaries"],
      ];
      bodyHtml += `<div class="strix-acc-list">`;
      for (const [k, lbl, desc] of boolRows) {
        if (!filterMatch(lbl + " " + desc)) continue;
        const on = Boolean(perms[k]);
        bodyHtml += `<div class="strix-acc-row"><div><strong>${lbl}</strong><small>${desc}</small></div><button type="button" class="strix-pill ${on ? "ok" : "off"}" data-perm-bool="${k}">${on ? "Enabled" : "Off"}</button></div>`;
      }
      const modeRows = [
        ["computer_use", "Computer Use (Cua Driver)", "Control apps via accessibility tree & typed browser automation", ["off", "read_only", "ask"]],
        ["coding_agents", "Coding Agents (Worktrees)", "Launch Claude Code / Codex in isolated git worktrees", ["off", "ask", "allow"]],
        ["destructive_policy", "Terminal & Destructive Writes", "Policy for shell commands and mutating MCP actions", ["block", "ask", "allow"]],
      ];
      for (const [k, lbl, desc, opts] of modeRows) {
        if (!filterMatch(lbl + " " + desc)) continue;
        const cur = String(perms[k] || opts[0]);
        bodyHtml += `<div class="strix-acc-row"><div><strong>${lbl}</strong><small>${desc}</small></div><select class="strix-acc-sel" data-perm-mode="${k}">${opts.map((o) => `<option value="${o}" ${o === cur ? "selected" : ""}>${o.replace("_", " ")}</option>`).join("")}</select></div>`;
      }
      bodyHtml += `</div>`;
    } else if (curAccTab === "folders") {
      const folders = caps.shared_folders || [];
      bodyHtml += `<div class="strix-acc-form">
        <input class="strix-acc-inp" id="strixFldLabel" placeholder="Label (e.g. Cyber Notes)">
        <input class="strix-acc-inp" id="strixFldPath" placeholder="/path/to/folder">
        <select class="strix-acc-sel" id="strixFldMode"><option value="index">Read + Index</option><option value="read_only">Read-Only</option><option value="off">Off</option></select>
        <button type="button" class="strix-acc-btn" id="strixFldAddBtn">Share Folder</button>
      </div><div class="strix-acc-list">`;
      for (const f of folders) {
        if (!filterMatch((f.label || "") + " " + (f.path || ""))) continue;
        bodyHtml += `<div class="strix-acc-row"><div><strong>${escHtml(f.label)}</strong><small>${escHtml(f.path)}</small></div>
          <div style="display:flex;gap:6px;align-items:center;">
            <span class="strix-pill ${pillClass(f.mode)}">${escHtml(f.mode)}</span>
            <button type="button" class="strix-acc-btn" data-fld-del="${escHtml(f.id)}">Remove</button>
          </div></div>`;
      }
      bodyHtml += `</div>`;
    } else if (curAccTab === "search") {
      const providers = [
        ["brave_mcp", "Brave Search MCP", "@modelcontextprotocol/server-brave-search", keys.brave],
        ["brave_api", "Brave Web Search API", "Direct REST search fallback", keys.brave],
        ["exa", "Exa.ai Search", "Neural & research page search", keys.exa],
        ["tavily", "Tavily Search", "AI web & citation search", keys.tavily],
        ["serper", "Serper.dev Google SERP", "Fast organic web search", keys.serper],
        ["ddgs_fallback", "DuckDuckGo / Wiki Fallback", "Keyless backup search", true],
      ];
      bodyHtml += `<div class="strix-acc-list">`;
      for (const [k, lbl, desc, hasKey] of providers) {
        if (!filterMatch(lbl + " " + desc)) continue;
        const on = Boolean(searchP[k]);
        bodyHtml += `<div class="strix-acc-row"><div><strong>${lbl} <span style="font-size:11px;color:${hasKey ? "#34d399" : "#94a3b8"}">(${hasKey ? "Key Ready" : "No Key"})</span></strong><small>${desc}</small></div>
          <button type="button" class="strix-pill ${on ? "ok" : "off"}" data-search-toggle="${k}">${on ? "Enabled" : "Off"}</button></div>`;
      }
      const mcpServers = (caps.mcp && caps.mcp.servers) || [];
      for (const s of mcpServers) {
        bodyHtml += `<div class="strix-acc-row"><div><strong>MCP · ${escHtml(s.name)}</strong><small>${s.connected ? `${s.tools} tools active` : (s.error || "disconnected")}</small></div>
          <span class="strix-pill ${s.connected ? "ok" : "off"}">${s.connected ? "Connected" : "Idle"}</span></div>`;
      }
      bodyHtml += `</div><div><button type="button" class="strix-acc-btn" id="strixMcpReloadBtn">Reload MCP Servers</button></div>`;
    } else if (curAccTab === "tutor") {
      const [subsRes, lesRes] = await Promise.all([
        fetch("/v1/tutor/subjects").then((r) => (r.ok ? r.json() : { subjects: [] })).catch(() => ({ subjects: [] })),
        fetch("/v1/tutor/lessons").then((r) => (r.ok ? r.json() : { lessons: [] })).catch(() => ({ lessons: [] })),
      ]);
      const subs = subsRes.subjects || [];
      const lessons = lesRes.lessons || [];
      const folders = caps.shared_folders || [];
      bodyHtml += `<div class="strix-acc-form">
        <input class="strix-acc-inp" id="strixTutSubject" placeholder="Subject (e.g. Cybersecurity, Linux, Rust)">
        <input class="strix-acc-inp" id="strixTutTopic" placeholder="Lesson Topic (e.g. WireGuard & NAT)">
        <select class="strix-acc-sel" id="strixTutFolder"><option value="">All Shared Folders</option>${folders.map((f) => `<option value="${escHtml(f.id)}">${escHtml(f.label)}</option>`).join("")}</select>
        <button type="button" class="strix-acc-btn" id="strixTutGenBtn">Teach / Present</button>
      </div><div class="strix-acc-list">`;
      for (const l of lessons.slice(0, 6)) {
        bodyHtml += `<div class="strix-acc-row"><div><strong>${escHtml(l.topic)}</strong><small>${escHtml(l.subject_id)} · ${l.slide_count} slides · ${l.quiz_count} quiz Qs</small></div>
          <button type="button" class="strix-acc-btn" data-tut-open="${escHtml(l.id)}">Present</button></div>`;
      }
      if (!lessons.length && subs.length) {
        for (const s of subs) {
          bodyHtml += `<div class="strix-acc-row"><div><strong>${escHtml(s.name)}</strong><small>${escHtml(s.description || "Ready for lesson")}</small></div></div>`;
        }
      }
      bodyHtml += `</div>`;
    } else if (curAccTab === "agents") {
      const jobsRes = await fetch("/v1/dispatch/jobs").then((r) => (r.ok ? r.json() : { jobs: [] })).catch(() => ({ jobs: [] }));
      const jobs = jobsRes.jobs || [];
      bodyHtml += `<div class="strix-acc-form">
        <select class="strix-acc-sel" id="strixAgCli"><option value="claude">Claude Code</option><option value="codex">Codex CLI</option></select>
        <input class="strix-acc-inp" id="strixAgRepo" placeholder="Repo path or project name (e.g. halolive-0.2)">
        <input class="strix-acc-inp" id="strixAgTask" placeholder="Task for isolated git worktree...">
        <button type="button" class="strix-acc-btn" id="strixAgLaunchBtn">Launch Worktree</button>
      </div><div class="strix-acc-list">`;
      for (const j of jobs.slice(0, 8)) {
        bodyHtml += `<div class="strix-acc-row"><div><strong>${escHtml(j.agent)} · ${escHtml(j.repo_name)} (${escHtml(j.status)})</strong><small>${escHtml(j.branch)} — ${escHtml(j.task)}</small></div>
          <button type="button" class="strix-acc-btn" data-job-clean="${escHtml(j.id)}">Cleanup</button></div>`;
      }
      bodyHtml += `</div>`;
    } else if (curAccTab === "voice") {
      const nar = caps.narration || {};
      const vbd = await fetch("/v1/vbd/status").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
      bodyHtml += `<div class="strix-acc-list">
        <div class="strix-acc-row"><div><strong>Plain-English Narration Card</strong><small>Show clean diffs, errors, and slides on stage while speaking simple explanations</small></div>
          <button type="button" class="strix-pill ${nar.plain_english_card ? "ok" : "off"}" data-nar-toggle="plain_english_card">${nar.plain_english_card ? "Enabled" : "Off"}</button></div>
        <div class="strix-acc-row"><div><strong>VBD Voice / Handy Bridge</strong><small>Hotkey: ${escHtml(vbd.handy_hotkey || "Left Command")} · Webhook: <code>POST /v1/vbd/dictate</code></small></div>
          <button type="button" class="strix-pill ${nar.vbd_voice_bridge ? "ok" : "off"}" data-nar-toggle="vbd_voice_bridge">${nar.vbd_voice_bridge ? "Enabled" : "Off"}</button></div>
      </div>
      <div class="strix-acc-form">
        <input class="strix-acc-inp" id="strixVbdTestTxt" placeholder="Send test dictated phrase into StrixLive...">
        <button type="button" class="strix-acc-btn" id="strixVbdSendBtn">Send Dictation</button>
      </div>`;
    }

    main.innerHTML = bodyHtml;

    const closeBtn = document.getElementById("strixAccCloseBtn");
    if (closeBtn) closeBtn.addEventListener("click", () => { accModal.hidden = true; });
    main.querySelectorAll("[data-perm-bool]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.permBool;
        postCaps({ permissions: { [k]: !perms[k] }, reload_mcp: k === "web_search" });
      });
    });
    main.querySelectorAll("[data-perm-mode]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const k = sel.dataset.permMode;
        postCaps({ permissions: { [k]: sel.value }, reload_mcp: k === "computer_use" });
      });
    });
    main.querySelectorAll("[data-search-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.searchToggle;
        postCaps({ search_providers: { [k]: !searchP[k] }, reload_mcp: k === "brave_mcp" });
      });
    });
    main.querySelectorAll("[data-nar-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.narToggle;
        const cur = Boolean((caps.narration || {})[k]);
        postCaps({ narration: { [k]: !cur } });
      });
    });
    const addFldBtn = document.getElementById("strixFldAddBtn");
    if (addFldBtn) {
      addFldBtn.addEventListener("click", async () => {
        const label = document.getElementById("strixFldLabel").value.trim();
        const path = document.getElementById("strixFldPath").value.trim();
        const mode = document.getElementById("strixFldMode").value;
        if (!path) return;
        await fetch("/v1/capabilities/folders", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ label: label || path.split("/").pop(), path, mode, reindex: mode === "index" }),
        });
        capCache = null;
        await renderAccessModal();
      });
    }
    main.querySelectorAll("[data-fld-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/v1/capabilities/folders?id=${encodeURIComponent(btn.dataset.fldDel)}`, { method: "DELETE" });
        capCache = null;
        await renderAccessModal();
      });
    });
    const mcpReload = document.getElementById("strixMcpReloadBtn");
    if (mcpReload) mcpReload.addEventListener("click", () => postCaps({ reload_mcp: true, reload_sync: true }));

    const tutBtn = document.getElementById("strixTutGenBtn");
    if (tutBtn) {
      tutBtn.addEventListener("click", async () => {
        const sub = document.getElementById("strixTutSubject").value.trim() || "General";
        const topic = document.getElementById("strixTutTopic").value.trim();
        const fid = document.getElementById("strixTutFolder").value;
        if (!topic) return;
        await fetch("/v1/tutor/subjects", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: sub, folder_ids: fid ? [fid] : [] }),
        });
        await fetch("/v1/tutor/lessons", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ subject: sub, topic }),
        });
        await refreshStageCard(true);
        await renderAccessModal();
      });
    }
    main.querySelectorAll("[data-tut-open]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch("/v1/tutor/present", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lesson_id: btn.dataset.tutOpen, slide_index: 0 }),
        });
        accModal.hidden = true;
        await refreshStageCard(true);
      });
    });

    const agBtn = document.getElementById("strixAgLaunchBtn");
    if (agBtn) {
      agBtn.addEventListener("click", async () => {
        const agent = document.getElementById("strixAgCli").value;
        const repo_path = document.getElementById("strixAgRepo").value.trim();
        const task = document.getElementById("strixAgTask").value.trim();
        if (!task) return;
        await fetch("/v1/dispatch/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ agent, repo_path, task }),
        });
        await refreshStageCard(true);
        await renderAccessModal();
      });
    }
    main.querySelectorAll("[data-job-clean]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch("/v1/dispatch/cleanup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_id: btn.dataset.jobClean }),
        });
        await renderAccessModal();
      });
    });
    const vbdBtn = document.getElementById("strixVbdSendBtn");
    if (vbdBtn) {
      vbdBtn.addEventListener("click", async () => {
        const text = document.getElementById("strixVbdTestTxt").value.trim();
        if (!text) return;
        await fetch("/v1/vbd/dictate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, source: "ui_test" }),
        });
        await refreshStageCard(true);
      });
    }
  }

  accModal.querySelectorAll("[data-acc-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      curAccTab = btn.dataset.accTab;
      accModal.querySelectorAll("[data-acc-tab]").forEach((b) => b.classList.toggle("on", b === btn));
      renderAccessModal();
    });
  });
  const accSearch = document.getElementById("strixAccSearch");
  if (accSearch) {
    accSearch.addEventListener("input", () => {
      accFilter = accSearch.value.trim().toLowerCase();
      renderAccessModal();
    });
  }
  accModal.addEventListener("click", (e) => { if (e.target === accModal) accModal.hidden = true; });
  const accOpenBtn = document.getElementById("strixAccessBtn");
  if (accOpenBtn) {
    accOpenBtn.addEventListener("click", () => {
      capCache = null;
      accModal.hidden = false;
      renderAccessModal();
    });
  }

  let lastCardId = "";
  async function refreshStageCard(forceShow = false) {
    try {
      const r = await fetch("/v1/stage/card");
      if (!r.ok) return;
      const d = await r.json();
      if (!d.active || !d.card) {
        if (forceShow) stageCard.hidden = true;
        return;
      }
      const c = d.card;
      const changed = c.id !== lastCardId;
      lastCardId = c.id;
      document.getElementById("strixStageKind").textContent = String(c.kind || "NOTE").toUpperCase();
      document.getElementById("strixStageTitle").textContent = c.title || "Stage";
      const safeBody = escHtml(c.body || "").replace(/```([\\s\\S]*?)```/g, (_, code) => `<pre>${code}</pre>`);
      document.getElementById("strixStageBody").innerHTML = safeBody;
      const foot = document.getElementById("strixStageFoot");
      const meta = c.metadata || {};
      if (meta.lesson_id) {
        const idx = Number(meta.slide_index || 0);
        const cnt = Number(meta.slide_count || 1);
        foot.innerHTML = `<button type="button" class="strix-acc-btn" id="strixSlidePrev" ${idx <= 0 ? "disabled" : ""}>Prev</button>
          <span style="font-size:12px;color:#94a3b8;">Slide ${idx + 1}/${cnt}</span>
          <button type="button" class="strix-acc-btn" id="strixSlideNext" ${idx >= cnt - 1 ? "disabled" : ""}>Next</button>`;
        const prevBtn = document.getElementById("strixSlidePrev");
        const nextBtn = document.getElementById("strixSlideNext");
        if (prevBtn) prevBtn.addEventListener("click", async () => {
          await fetch("/v1/tutor/present", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lesson_id: meta.lesson_id, slide_index: Math.max(0, idx - 1) }) });
          refreshStageCard(true);
        });
        if (nextBtn) nextBtn.addEventListener("click", async () => {
          await fetch("/v1/tutor/present", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lesson_id: meta.lesson_id, slide_index: Math.min(cnt - 1, idx + 1) }) });
          refreshStageCard(true);
        });
      } else {
        foot.innerHTML = `<button type="button" class="strix-acc-btn" id="strixCardClear">Dismiss</button>`;
        const clr = document.getElementById("strixCardClear");
        if (clr) clr.addEventListener("click", async () => {
          await fetch("/v1/stage/card/clear", { method: "POST" });
          stageCard.hidden = true;
        });
      }
      if (forceShow || changed) stageCard.hidden = false;
    } catch {}
  }

  const stageBtnEl = document.getElementById("strixStageBtn");
  if (stageBtnEl) {
    stageBtnEl.addEventListener("click", () => {
      if (stageCard.hidden) refreshStageCard(true);
      else stageCard.hidden = true;
    });
  }
  const stageCloseEl = document.getElementById("strixStageClose");
  if (stageCloseEl) stageCloseEl.addEventListener("click", () => { stageCard.hidden = true; });

  async function pollApprovals() {
    if (document.hidden) return;
    try {
      const r = await fetch("/v1/capabilities/approvals");
      if (!r.ok) return;
      const d = await r.json();
      const pending = d.pending || [];
      if (!pending.length) { aprToast.hidden = true; return; }
      const item = pending[0];
      aprToast.hidden = false;
      aprToast.innerHTML = `<div style="font-size:12px;color:#fbbf24;font-weight:700;margin-bottom:4px;">APPROVAL REQUIRED · ${escHtml(item.source || "tool")}</div>
        <div style="font-size:13.5px;margin-bottom:10px;">${escHtml(item.summary || item.tool)}</div>
        <div style="display:flex;gap:8px;justify-content:flex-end;">
          <button type="button" class="strix-pill off" id="strixAprDeny">Deny</button>
          <button type="button" class="strix-pill ok" id="strixAprAllow">Approve Once</button>
        </div>`;
      document.getElementById("strixAprAllow").addEventListener("click", async () => {
        await fetch("/v1/capabilities/approvals/resolve", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: item.id, approved: true }) });
        pollApprovals();
      });
      document.getElementById("strixAprDeny").addEventListener("click", async () => {
        await fetch("/v1/capabilities/approvals/resolve", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: item.id, approved: false }) });
        pollApprovals();
      });
    } catch {}
  }

  refreshStageCard(false);
  setInterval(() => refreshStageCard(false), 3000);
  setInterval(pollApprovals, 1500);
})();
</script>
"""


_UPSTREAM_WIRE_FN = """function wire(client) {
  let said = "";
  client.addEventListener("telemetry", (e) => {
    const t = e.detail || {};
    document.body.classList.toggle("speaking", t.state === "speaking");
    if (t.mood && t.mood !== (ENGINE_MOOD[S.mood] || S.mood)) { S.mood = studioMood(t.mood); drawTag(); if (S.tab === "express") renderDrawer(); }
  });
  client.addEventListener("state", (e) => {
    const st = e.detail?.state;
    if (st === "failed" || st === "disconnected") setLive("bad", "Connection lost");
  });
  client.addEventListener("event", (e) => {
    const ev = e.detail || {};
    if (ev.type === "user.speech_start") setCaption("…", { you: true });
    else if (ev.type === "user.transcript" && ev.text) { said = ""; setCaption(ev.text, { you: true }); }
    else if (ev.type === "assistant.text_delta" && ev.text) { said += ev.text; setCaption(spoken(said)); }
    else if (ev.type === "assistant.turn_end") { if (ev.text) setCaption(spoken(ev.text), { fade: 7000 }); said = ""; }
    else if (ev.type === "call.error") toast(ev.error);
    else if (ev.type === "bridge.agent_connected" || ev.type === "bridge.agent_disconnected") refreshRuntime();
  });
}"""

_STRIX_SYNCED_WIRE_FN = """function wire(client) {
  let saidDelta = "";
  let capQueue = [];
  let activeSeg = null;
  let lastSpokenText = "";
  let sawSpeakSegment = false;
  let turnEnded = false;
  let speakingNow = false;
  let capTick = null;
  let anchorWaitTimer = null;

  function clearCapSchedule() {
    if (capTick) { clearInterval(capTick); capTick = null; }
    if (anchorWaitTimer) { clearTimeout(anchorWaitTimer); anchorWaitTimer = null; }
  }
  function resetCaptions({ hide = false } = {}) {
    clearCapSchedule();
    capQueue = [];
    activeSeg = null;
    lastSpokenText = "";
    saidDelta = "";
    sawSpeakSegment = false;
    turnEnded = false;
    if (hide) setCaption("");
  }
  function pumpCaption() {
    if (!activeSeg) {
      clearCapSchedule();
      if (!capQueue.length && turnEnded && lastSpokenText) setCaption(lastSpokenText, { fade: 3500 });
      return;
    }
    const now = performance.now();
    const elapsed = Math.max(0, now - activeSeg.startedAt);
    const dur = Math.max(400, activeSeg.durationMs || 1500);
    const frac = Math.min(1, Math.max(0.08, (elapsed + 60) / dur));
    const nWords = Math.max(1, Math.ceil(frac * activeSeg.words.length));
    const shown = activeSeg.words.slice(0, nWords).join(" ");
    const combined = lastSpokenText ? `${lastSpokenText} ${shown}` : shown;
    setCaption(combined);
    if (elapsed >= dur) {
      lastSpokenText = lastSpokenText ? `${lastSpokenText} ${activeSeg.text}` : activeSeg.text;
      activeSeg = capQueue.length ? capQueue.shift() : null;
      if (activeSeg) {
        activeSeg.startedAt = now;
      } else {
        clearCapSchedule();
        if (turnEnded || !speakingNow) setCaption(lastSpokenText, { fade: 3500 });
      }
    }
  }
  function beginActiveSegment() {
    if (activeSeg || !capQueue.length) return;
    if (anchorWaitTimer) { clearTimeout(anchorWaitTimer); anchorWaitTimer = null; }
    activeSeg = capQueue.shift();
    activeSeg.startedAt = performance.now();
    pumpCaption();
    if (!capTick) capTick = setInterval(pumpCaption, 50);
  }
  function scheduleSegmentStart() {
    if (activeSeg || !capQueue.length) return;
    if (speakingNow) {
      beginActiveSegment();
    } else if (!anchorWaitTimer) {
      anchorWaitTimer = setTimeout(() => {
        anchorWaitTimer = null;
        beginActiveSegment();
      }, 450);
    }
  }

  client.addEventListener("telemetry", (e) => {
    const t = e.detail || {};
    const wasSpeaking = speakingNow;
    speakingNow = t.state === "speaking";
    document.body.classList.toggle("speaking", speakingNow);
    if (speakingNow && !wasSpeaking && !activeSeg && capQueue.length) {
      beginActiveSegment();
    } else if (!speakingNow && wasSpeaking && !activeSeg && !capQueue.length && lastSpokenText) {
      setCaption(lastSpokenText, { fade: 3500 });
    }
    if (t.mood && t.mood !== (ENGINE_MOOD[S.mood] || S.mood)) { S.mood = studioMood(t.mood); drawTag(); if (S.tab === "express") renderDrawer(); }
  });
  client.addEventListener("state", (e) => {
    const st = e.detail?.state;
    if (st === "failed" || st === "disconnected") { resetCaptions(); setLive("bad", "Connection lost"); }
  });
  client.addEventListener("event", (e) => {
    const ev = e.detail || {};
    if (ev.type === "user.speech_start") { resetCaptions(); setCaption("…", { you: true }); }
    else if (ev.type === "user.transcript" && ev.text) { resetCaptions(); setCaption(ev.text, { you: true }); }
    else if (ev.type === "assistant.barge_in") { resetCaptions({ hide: true }); }
    else if (ev.type === "assistant.speak_segment") {
      if (ev.index === 0) resetCaptions();
      sawSpeakSegment = true;
      const clean = spoken(ev.spoken_text || ev.text || "");
      if (clean) {
        const durMs = Number(ev.duration_ms) > 0
          ? Number(ev.duration_ms)
          : Math.max(700, Math.min(30000, Math.round((clean.length / 14.5) * 1000)));
        capQueue.push({ text: clean, words: clean.split(/\\s+/), durationMs: durMs });
        scheduleSegmentStart();
      }
    }
    else if (ev.type === "assistant.text_delta" && ev.text) {
      saidDelta += ev.text;
      if (!sawSpeakSegment && !capQueue.length && !activeSeg) {
        const clean = spoken(saidDelta);
        if (clean) setCaption(clean);
      }
    }
    else if (ev.type === "assistant.turn_end") {
      turnEnded = true;
      if (!sawSpeakSegment && ev.text) {
        setCaption(spoken(ev.text), { fade: 5000 });
        saidDelta = "";
      } else if (!activeSeg && !capQueue.length && lastSpokenText) {
        setCaption(lastSpokenText, { fade: 3500 });
      }
    }
    else if (ev.type === "call.error") toast(ev.error);
    else if (ev.type === "bridge.agent_connected" || ev.type === "bridge.agent_disconnected") refreshRuntime();
  });
}"""


def rebrand_index_html(html: str) -> str:
    """Rewrite visible SparkLive UI branding to StrixLive and inject PiP & caption sync."""
    out = html.replace("<title>SparkLive</title>", "<title>StrixLive</title>")
    out = out.replace("</svg>\n    SparkLive\n", "</svg>\n    StrixLive\n")
    out = out.replace("</svg>\r\n    SparkLive\r\n", "</svg>\r\n    StrixLive\r\n")
    out = out.replace(
        "SparkLive is waiting for Glitter to come up on this box.",
        "StrixLive is waiting for the engine to come up on this box.",
    )
    out = out.replace(
        "SparkLive performs what it says and does.",
        "StrixLive performs what it says and does.",
    )
    out = out.replace("in a SparkLive folder.", "in a StrixLive folder.")
    out = out.replace(
        'const ENGINE_MOOD = { thoughtful: "think", playful: "smug", excited: "amped", soft: "warm" };',
        'const ENGINE_MOOD = { thoughtful: "think", playful: "smug", excited: "amped", soft: "soft" };',
    )
    out = out.replace(
        'const studioMood = (m) => Object.keys(ENGINE_MOOD).find((k) => ENGINE_MOOD[k] === m && k !== "soft") || m;',
        'const studioMood = (m) => Object.keys(ENGINE_MOOD).find((k) => ENGINE_MOOD[k] === m) || m;',
    )
    out = out.replace(_UPSTREAM_WIRE_FN, _STRIX_SYNCED_WIRE_FN)
    out = out.replace(_UPSTREAM_WIRE_FN.replace("\n", "\r\n"), _STRIX_SYNCED_WIRE_FN)
    if "</style>" in out and "pip-custom" not in out:
        out = out.replace("</style>", _PIP_ENHANCE_CSS + "</style>", 1)
    if "</body>" in out and "strixlive.pip.v1" not in out:
        out = out.replace("</body>", _PIP_ENHANCE_JS + "</body>", 1)
    return out


def _install_strixlive_branding(app: Any, sparklive_root: Path, *, engine_url: str = "") -> None:
    if getattr(app, "_strixlive_branding_installed", False):
        return
    from aiohttp import web

    index_path = sparklive_root / "web" / "index.html"
    proxy_base = engine_url.rstrip("/")

    def _get_av_mgr(app_obj: Any) -> Any:
        return app_obj.get("_halolive_av_mgr")

    def _get_cam(app_obj: Any) -> Any:
        mgr = _get_av_mgr(app_obj)
        if mgr is not None:
            return mgr.camera
        return app_obj.get("_halolive_local_cam")

    @web.middleware
    async def _branding_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
        if request.method == "GET" and request.path in ("/", "/index.html") and index_path.is_file():
            raw = index_path.read_text(encoding="utf-8")
            return web.Response(
                text=rebrand_index_html(raw),
                content_type="text/html",
                headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
            )
        if request.method == "GET" and request.path == "/health":
            resp = await handler(request)
            mgr = _get_av_mgr(request.app)
            lat_box = request.app.get("_halolive_latency") or {}
            if resp.status == 200 and isinstance(resp, web.Response) and resp.body:
                try:
                    data = json.loads(resp.body.decode("utf-8"))
                    if isinstance(data, dict):
                        import socket

                        data.setdefault("hostname", socket.gethostname())
                        lat = data.setdefault("latency", {})
                        for k in ("first_audio_ms", "turn_total_ms", "barge_in_ms"):
                            if lat_box.get(k) is not None:
                                lat[k] = lat_box[k]
                        if mgr is not None:
                            st = mgr.status()
                            stack = data.setdefault("stack", {})
                            if st.get("active_camera") and st.get("vision_source") != "browser":
                                stack["camera"] = st.get("active_camera_label") or st["active_camera"]
                            else:
                                stack.setdefault("camera", "Browser WebRTC")
                            if st.get("active_mic"):
                                stack["mic"] = st.get("active_mic_label") or st["active_mic"]
                            else:
                                stack.setdefault("mic", "Browser WebRTC")
                            data["local_av"] = {
                                "active_camera": st.get("active_camera"),
                                "active_mic": st.get("active_mic"),
                                "vision_source": st.get("vision_source"),
                            }
                        return web.json_response(data)
                except Exception:
                    pass
            return resp
        if request.method == "GET" and request.path == "/v1/local/av/sources":
            mgr = _get_av_mgr(request.app)
            if mgr is None:
                return web.json_response(
                    {
                        "ok": True,
                        "cameras": [],
                        "mics": [],
                        "active_camera": None,
                        "active_mic": None,
                        "vision_source": "auto",
                        "has_frame": False,
                    }
                )
            return web.json_response(await asyncio.to_thread(mgr.status))
        if request.method == "POST" and request.path == "/v1/local/av/select":
            mgr = _get_av_mgr(request.app)
            if mgr is None:
                return web.json_response({"ok": False, "error": "local AV manager unavailable"}, status=404)
            try:
                body = await request.json()
            except Exception:
                body = {}
            if not isinstance(body, dict):
                body = {}
            st = await asyncio.to_thread(
                mgr.select,
                camera=body.get("camera"),
                mic=body.get("mic"),
                vision_source=body.get("vision_source"),
                browser_cam_active=body.get("browser_cam_active"),
            )
            request.app["_halolive_local_cam"] = mgr.camera
            return web.json_response(st)
        if request.method == "GET" and request.path == "/v1/local/camera/status":
            cam = _get_cam(request.app)
            return web.json_response(
                {
                    "ok": True,
                    "active": cam is not None,
                    "device": cam.device if cam is not None else None,
                    "framerate": cam.framerate if cam is not None else None,
                    "frame_seq": cam.frame_seq if cam is not None else 0,
                    "has_frame": bool(cam is not None and cam.latest_jpeg() is not None),
                }
            )
        if request.method == "GET" and request.path == "/v1/local/camera.mjpg":
            cam = _get_cam(request.app)
            if cam is None:
                return web.Response(status=404, text="local camera inactive")
            resp = web.StreamResponse(
                status=200,
                reason="OK",
                headers={
                    "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                    "Cache-Control": "no-store, no-cache, must-revalidate",
                    "Pragma": "no-cache",
                },
            )
            await resp.prepare(request)
            seq = -1
            try:
                while (
                    not cam.is_stopped()
                    and request.transport is not None
                    and not request.transport.is_closing()
                ):
                    new_seq, jpg = await asyncio.to_thread(cam.wait_next_jpeg, seq, 1.0)
                    if cam.is_stopped():
                        break
                    if not jpg or new_seq == seq:
                        continue
                    seq = new_seq
                    part = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                    await resp.write(part)
            except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
                pass
            return resp
        if request.method == "GET" and request.path == "/v1/local/camera.jpg":
            cam = _get_cam(request.app)
            if cam is None:
                return web.Response(status=404, text="local camera inactive")
            jpg = cam.latest_jpeg()
            if not jpg:
                return web.Response(status=204)
            return web.Response(
                body=jpg,
                content_type="image/jpeg",
                headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
            )
        if proxy_base and (
            request.path.startswith("/v1/memory/")
            or request.path.startswith("/v1/motion/v2/")
            or request.path.startswith("/v1/capabilities")
            or request.path.startswith("/v1/tutor/")
            or request.path.startswith("/v1/stage/")
            or request.path.startswith("/v1/dispatch/")
            or request.path.startswith("/v1/vbd/")
            or request.path in ("/v1/live/voice_ref", "/v1/images/generations")
        ):
            import aiohttp

            target = f"{proxy_base}{request.rel_url}"
            req_body = await request.read()
            fwd_headers = {}
            if request.content_type:
                fwd_headers["Content-Type"] = request.headers.get("Content-Type", "application/json")
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180.0)) as sess:
                    async with sess.request(request.method, target, data=req_body or None, headers=fwd_headers) as up:
                        raw_out = await up.read()
                        return web.Response(
                            status=up.status,
                            body=raw_out,
                            content_type=up.content_type or "application/json",
                            headers={"Cache-Control": "no-store"},
                        )
            except Exception as exc:
                return web.json_response({"ok": False, "error": f"engine proxy error: {exc}"}, status=502)
        return await handler(request)

    app.middlewares.insert(0, _branding_middleware)
    app._strixlive_branding_installed = True


def main() -> None:
    sparklive_root = _ensure_sparklive_path()
    import bridge.call_session as call_session

    call_session.EnergyVAD = HaloVAD  # type: ignore[misc]

    brain_mode = os.environ.get("HALOLIVE_BRAIN", "cascade").strip().lower() or "cascade"
    orig_mount = call_session.mount_bridge_routes

    if brain_mode == "moshi":

        def _mount_moshi_routes(app: Any, *, engine_url: str, hub: Any = None, initial_config: Any = None) -> Any:
            from halolive.local_av import start_local_av_if_enabled

            _install_strixlive_branding(app, sparklive_root, engine_url=engine_url)
            bridge_obj = orig_mount(app, engine_url=engine_url, hub=hub, initial_config=initial_config)
            worker_box: dict[str, Any] = {"worker": None, "feeders": []}

            async def _start_moshi(_app: Any) -> None:
                loop = asyncio.get_running_loop()
                w = MoshiDuplexWorker(engine_url=engine_url, bridge=bridge_obj, hub=hub, loop=loop)
                feeders, av_mgr = start_local_av_if_enabled(bridge_obj, loop)
                worker_box["worker"] = w
                worker_box["feeders"] = feeders
                _app["_halolive_av_mgr"] = av_mgr
                _app["_halolive_local_cam"] = av_mgr.camera

            async def _moshi_ingest(pcm_bytes: bytes) -> None:
                w = worker_box.get("worker")
                if w is not None:
                    w.push_pcm16k(pcm_bytes)

            orig_barge_in = bridge_obj.barge_in

            async def _moshi_barge_in(*, reason: str = "user_interrupt") -> None:
                w = worker_box.get("worker")
                if w is not None:
                    w.reset()
                await orig_barge_in(reason=reason)

            async def _stop_worker(_app: Any) -> None:
                w = worker_box.get("worker")
                if w is not None:
                    w.stop()
                for feeder in worker_box.get("feeders") or ():
                    feeder.stop()

            bridge_obj.ingest_mic_pcm16k = _moshi_ingest  # type: ignore[method-assign]
            bridge_obj.barge_in = _moshi_barge_in  # type: ignore[method-assign]
            app.on_startup.append(_start_moshi)
            app.on_shutdown.append(_stop_worker)
            app.on_cleanup.append(_stop_worker)
            return bridge_obj

        call_session.mount_bridge_routes = _mount_moshi_routes  # type: ignore[assignment]
    else:

        def _mount_cascade_routes(app: Any, *, engine_url: str, hub: Any = None, initial_config: Any = None) -> Any:
            from halolive.local_av import start_local_av_if_enabled

            _install_strixlive_branding(app, sparklive_root, engine_url=engine_url)
            bridge_obj = orig_mount(app, engine_url=engine_url, hub=hub, initial_config=initial_config)
            latency_box: dict[str, Any] = {
                "first_audio_ms": None,
                "turn_total_ms": None,
                "barge_in_ms": None,
            }
            app["_halolive_latency"] = latency_box
            _install_cascade_hooks(bridge_obj, hub, latency_box=latency_box)

            async def _start_feeders(_app: Any) -> None:
                loop = asyncio.get_running_loop()
                feeders, av_mgr = start_local_av_if_enabled(bridge_obj, loop)
                _app["_halolive_av_mgr"] = av_mgr
                _app["_halolive_local_cam"] = av_mgr.camera
                _app["_halolive_local_feeders"] = feeders

            async def _stop_feeders(_app: Any) -> None:
                for feeder in _app.get("_halolive_local_feeders") or ():
                    feeder.stop()

            app.on_startup.append(_start_feeders)
            app.on_shutdown.append(_stop_feeders)
            app.on_cleanup.append(_stop_feeders)
            return bridge_obj

        call_session.mount_bridge_routes = _mount_cascade_routes  # type: ignore[assignment]

    import gateway.webrtc_gateway as webrtc_gateway

    webrtc_gateway.main()


if __name__ == "__main__":
    main()
