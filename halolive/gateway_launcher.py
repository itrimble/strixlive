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
import subprocess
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


from halolive.gateway_vision import (
    _VISUAL_QUERY_RE,
    _should_attach_camera,
    should_attach_camera,
    should_attach_screen,
)
from halolive.turn_memory import TurnMemory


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
        "listen_buf": bytearray(),
        "last_listen_post_at": 0.0,
        "last_listen_cam_at": 0.0,
        "last_presence_cam_at": 0.0,
        "last_tool_cue_at": 0.0,
        "pending_prosody_hint": "",
    }
    merger = IncompleteTurnMerger()
    memory = TurnMemory(bridge_obj, audible=lambda: bool(getattr(hub, "_last_broadcast_was_speaking", False)))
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
            frame_source = "camera" if snapshot_b64 is not None else ""
            if snapshot_b64 is None:
                from halolive.mind.capabilities import load_capabilities

                caps_p = (load_capabilities().get("permissions") or {})
                scr_box = getattr(bridge_obj, "_halolive_screen_box", None) or {}
                scr_b64 = str(scr_box.get("image_b64") or "")
                scr_at = float(scr_box.get("ts") or 0.0)
                if caps_p.get("screen_context", True) and should_attach_screen(user_text, vision_mode) and scr_b64 and (time.time() - scr_at) <= 20.0:
                    snapshot_b64 = scr_b64
                    frame_source = "screen"
                    app_name = str(scr_box.get("active_app") or "").strip()
                    win_title = str(scr_box.get("window_title") or "").strip()
                    if app_name or win_title:
                        ctx_line = f"[Active screen context: {app_name} — {win_title}]".strip()
                        system_hint = f"{ctx_line}\n{system_hint}".strip()
                    print(
                        f"[halolive-call] screen_attached bytes={len(scr_b64)} app={app_name!r}",
                        flush=True,
                    )
                elif _should_attach_camera(user_text, vision_mode):
                    cam_b64 = str(getattr(bridge_obj, "_latest_cam_b64", "") or "")
                    cam_at = float(getattr(bridge_obj, "_latest_cam_at", 0.0) or 0.0)
                    if cam_b64 and (time.time() - cam_at) <= 15.0:
                        snapshot_b64 = cam_b64
                        frame_source = "camera"
                        print(
                            f"[halolive-call] vision_attached bytes={len(cam_b64)} text={user_text[:60]!r}",
                            flush=True,
                        )
            if snapshot_b64:
                try:
                    from halolive.engine.npu_sidecar import npu_describe_image, npu_status
                    from halolive.mind.capabilities import load_capabilities

                    npu_cfg = load_capabilities().get("npu") or {}
                    v_mode = str(npu_cfg.get("vision_offload") or "off").strip().lower()
                    should_offload = bool(npu_cfg.get("enabled", True)) and (
                        v_mode == "all" or (v_mode == "camera" and frame_source == "camera")
                    )
                    if should_offload and npu_status().get("has_llm"):
                        v_prompt = (
                            f"Describe what you see concisely in 1-2 factual sentences to answer the caller's request: {user_text[:180]}"
                        )
                        desc = await asyncio.to_thread(npu_describe_image, snapshot_b64, prompt=v_prompt)
                        if desc:
                            obs = f"[Live NPU {frame_source} vision observation: {desc}]"
                            system_hint = f"{obs}\n{system_hint}".strip()
                            snapshot_b64 = None
                            print(
                                f"[halolive-call] npu_vision_offloaded source={frame_source} chars={len(desc)}",
                                flush=True,
                            )
                except Exception:
                    pass
            # Inject v0.4 presence, prosody, and hangout directives (0% GPU overhead)
            try:
                from halolive.mind.capabilities import load_capabilities
                from halolive.s2s.duplex_router import active_brain_mode, duplex_status, hangout_system_hint
                from halolive.video.presence_tracker import get_presence_tracker

                pres_cfg = load_capabilities().get("presence") or {}
                extra_hints: list[str] = []
                if pres_cfg.get("visual_presence", True):
                    p_ctx = get_presence_tracker().prompt_context()
                    if p_ctx:
                        extra_hints.append(p_ctx)
                if pres_cfg.get("prosody_affect", True):
                    p_hint = str(state.pop("pending_prosody_hint", "") or "").strip()
                    if p_hint:
                        extra_hints.append(p_hint)
                eff_mode = duplex_status().get("effective_mode") or active_brain_mode()
                if eff_mode == "hangout":
                    extra_hints.append(hangout_system_hint())
                if extra_hints:
                    system_hint = ("\n".join(extra_hints) + "\n" + system_hint).strip()
            except Exception:
                pass
            tool_cue_sent = False
            async for ev in orig_stream(
                user_text,
                system_hint=system_hint,
                history=history,
                snapshot_b64=snapshot_b64,
                cancel_event=cancel_event,
                **extra,
            ):
                # Pillar 3: 0 ms tool-wait visual micro-cue so Amanda reacts visibly while tools run.
                if (
                    not tool_cue_sent
                    and isinstance(ev, dict)
                    and str(ev.get("type") or "") in ("tool_call", "tool_start", "tool.start")
                ):
                    now_m = time.monotonic()
                    if (now_m - float(state.get("last_tool_cue_at") or 0.0)) >= 4.0 and not _is_echo_guarded():
                        tool_cue_sent = True
                        state["last_tool_cue_at"] = now_m

                        async def _fire_think_cue() -> None:
                            try:
                                http = await bridge_obj._session()
                                async with http.post(
                                    f"{bridge_obj.engine_url}/v1/live/direct",
                                    json={"mood": "thoughtful"},
                                    timeout=aiohttp.ClientTimeout(total=1.5),
                                ):
                                    pass
                            except Exception:
                                pass

                        import aiohttp

                        asyncio.create_task(_fire_think_cue())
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
            from halolive.engine.prosody import (
                analyze_user_prosody,
                format_prosody_hint,
                get_backchannel_controller,
                record_last_prosody,
            )
            from halolive.mind.capabilities import load_capabilities
            from halolive.mind.wake_word import get_wake_gate
            from halolive.s2s.duplex_router import active_brain_mode, omni_endpoint_url, try_omni_audio_turn
            from halolive.turn_detector import get_smart_turn_detector
            from halolive.vad import is_backchannel_utterance

            _cancel_hold()
            caps = load_capabilities()
            pres_cfg = caps.get("presence") or {}

            # Pillar 7: Optional direct Omni audio-to-audio turn when brain_mode=="omni" and endpoint set.
            if active_brain_mode() == "omni" and omni_endpoint_url():
                omni_res = await asyncio.to_thread(try_omni_audio_turn, audio_wav)
                if omni_res is not None:
                    try:
                        http = await bridge_obj._session()
                        if omni_res.get("pcm_b64"):
                            async with http.post(
                                f"{bridge_obj.engine_url}/v1/live/play_pcm",
                                json={
                                    "pcm_b64": omni_res["pcm_b64"],
                                    "sample_rate": int(omni_res.get("sample_rate") or 24000),
                                    "format": "s16le",
                                },
                                timeout=aiohttp.ClientTimeout(total=10.0),
                            ):
                                pass
                            print(
                                f"[halolive-call] omni_audio_turn ms={omni_res.get('latency_ms')} text={str(omni_res.get('text') or '')[:60]!r}",
                                flush=True,
                            )
                            return
                        if omni_res.get("text"):
                            async with http.post(
                                f"{bridge_obj.engine_url}/v1/live/speak",
                                json={"text": omni_res["text"], "mood": "warm"},
                                timeout=aiohttp.ClientTimeout(total=15.0),
                            ):
                                pass
                            return
                    except Exception:
                        pass

            # Run STT + Pillar 2 Smart Turn v3.2 (CPU ONNX) + Pillar 5 CPU Prosody in parallel (0 ms added!).
            async def _do_stt() -> dict[str, Any] | None:
                try:
                    http = await bridge_obj._session()
                    async with http.post(
                        f"{bridge_obj.engine_url}/v1/audio/transcriptions",
                        data=audio_wav,
                        headers={"Content-Type": "audio/wav"},
                        timeout=aiohttp.ClientTimeout(total=15.0),
                    ) as r:
                        if r.status != 200:
                            return None
                        return await r.json()
                except Exception:
                    return None

            async def _do_smart_turn() -> dict[str, Any] | None:
                if not pres_cfg.get("smart_turn", True):
                    return None
                det = get_smart_turn_detector()
                if not det.available:
                    return None
                try:
                    return await asyncio.to_thread(det.predict, audio_wav)
                except Exception:
                    return None

            async def _do_prosody() -> dict[str, Any] | None:
                if not pres_cfg.get("prosody_affect", True):
                    return None
                try:
                    return await asyncio.to_thread(analyze_user_prosody, audio_wav)
                except Exception:
                    return None

            stt, st_res, pros_res = await asyncio.gather(_do_stt(), _do_smart_turn(), _do_prosody())
            if stt is None:
                orig_launch_turn(audio_wav=audio_wav, attach_camera=attach_camera)
                return

            if pros_res is not None:
                record_last_prosody(pros_res)
                state["pending_prosody_hint"] = format_prosody_hint(pros_res)

            user_text = str(stt.get("text") or "").strip()
            if not user_text:
                return

            nar_cfg = (caps.get("narration") or {})
            if nar_cfg.get("backchannel_pass") and _is_echo_guarded() and is_backchannel_utterance(user_text):
                print(f"[halolive-call] backchannel_ignored text={user_text!r}", flush=True)
                return
            wake_res = get_wake_gate().filter_transcript(user_text)
            if not wake_res.get("accepted"):
                print(f"[halolive-call] wake_gate state={wake_res.get('state')} text={user_text!r}", flush=True)
                return
            user_text = str(wake_res.get("text") or user_text).strip()

            # Pillar 2: Combine Smart Turn v3.2 neural endpointing with regex fallback.
            action, merged = merger.accept_transcript(user_text)
            st_incomplete = bool(st_res and st_res.get("available") and not st_res.get("complete"))
            if st_res and st_res.get("available"):
                print(
                    f"[halolive-call] smart_turn complete={st_res.get('complete')} prob={st_res.get('probability')} ms={st_res.get('latency_ms')}",
                    flush=True,
                )
            if action == "commit" and st_incomplete and merger.hold_ms > 0 and not merger.has_held and merged:
                merger.pending_text = merged
                merger.has_held = True
                action = "hold"
                merged = None

            if action == "hold":
                state["pending_cam"] = bool(state.get("pending_cam") or attach_camera)
                # Pillar 5: Active non-interrupting avatar listening nod on long incomplete pauses.
                if pres_cfg.get("active_backchannel", True):
                    dur_s = float((pros_res or {}).get("dur_s") or 0.0)
                    cue = get_backchannel_controller().maybe_trigger_on_incomplete_pause(utterance_dur_s=dur_s)
                    if cue:

                        async def _fire_nod(gesture_name: str = cue) -> None:
                            try:
                                http = await bridge_obj._session()
                                async with http.post(
                                    f"{bridge_obj.engine_url}/v1/live/direct",
                                    json={"gesture": gesture_name},
                                    timeout=aiohttp.ClientTimeout(total=1.5),
                                ):
                                    pass
                            except Exception:
                                pass

                        asyncio.create_task(_fire_nod())

                hold_s = merger.hold_ms / 1000.0
                print(
                    f"[halolive-call] incomplete_hold ms={merger.hold_ms} smart_turn={st_incomplete} text={user_text!r}",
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
                        get_backchannel_controller().on_turn_committed()
                        print(f"[halolive-call] incomplete_timeout_commit text={flushed!r}", flush=True)
                        orig_launch_turn(text=flushed, attach_camera=cam_flag)

                state["hold_task"] = asyncio.create_task(_flush_after_hold())
                return

            if action == "commit" and merged:
                get_backchannel_controller().on_turn_committed()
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
        guarded = _is_echo_guarded()
        vad = getattr(bridge_obj, "vad", None)
        if vad is not None and hasattr(vad, "set_speaking"):
            vad.set_speaking(guarded)
            # Dynamic hangover tightening when Smart Turn or Hangout mode is active.
            try:
                from halolive.mind.capabilities import load_capabilities
                from halolive.turn_detector import get_smart_turn_detector

                pres_cfg = load_capabilities().get("presence") or {}
                want_ms = 320 if (
                    pres_cfg.get("brain_mode") in ("hangout", "omni")
                    or (pres_cfg.get("smart_turn", True) and get_smart_turn_detector().available)
                ) else int(os.environ.get("HALOLIVE_VAD_HANGOVER_MS", "550"))
                if hasattr(vad, "frame_ms") and vad.hangover_ms != want_ms:
                    vad.hangover_ms = want_ms
                    vad.hangover_frames = max(1, round(want_ms / vad.frame_ms))
            except Exception:
                pass
        await orig_ingest(pcm_bytes)

        # Pillar 1 & 4: Stream live 400 ms user mic (+ periodic fresh webcam frame) into reactive listening & presence tracker.
        now_m = time.monotonic()
        if not guarded and pcm_bytes:
            buf: bytearray = state["listen_buf"]
            buf.extend(pcm_bytes)
            if len(buf) >= 12800:  # 400 ms @ 16 kHz s16le
                chunk_pcm = bytes(buf[-12800:])
                buf.clear()
                rms = float(getattr(vad, "last_rms", 0.0) or 0.0)
                if rms >= 180.0 and (now_m - float(state.get("last_listen_post_at") or 0.0)) >= 0.36:
                    state["last_listen_post_at"] = now_m
                    try:
                        from halolive.mind.capabilities import load_capabilities

                        pres_cfg = load_capabilities().get("presence") or {}
                        if pres_cfg.get("reactive_listening", True) and hasattr(bridge_obj, "_session"):
                            cam_b64: str | None = None
                            if (now_m - float(state.get("last_listen_cam_at") or 0.0)) >= 1.2:
                                raw_cam = str(getattr(bridge_obj, "_latest_cam_b64", "") or "")
                                cam_at = float(getattr(bridge_obj, "_latest_cam_at", 0.0) or 0.0)
                                if raw_cam and (time.time() - cam_at) <= 6.0:
                                    cam_b64 = raw_cam
                                    state["last_listen_cam_at"] = now_m

                            async def _post_listen(raw_pcm: bytes = chunk_pcm, fb64: str | None = cam_b64) -> None:
                                import aiohttp
                                import base64

                                try:
                                    http = await bridge_obj._session()
                                    if fb64:
                                        payload = {
                                            "pcm16_b64": base64.b64encode(raw_pcm).decode("ascii"),
                                            "frame_b64": fb64,
                                        }
                                        async with http.post(
                                            f"{bridge_obj.engine_url}/v1/live/listen_feed",
                                            json=payload,
                                            timeout=aiohttp.ClientTimeout(total=1.2),
                                        ):
                                            pass
                                    else:
                                        async with http.post(
                                            f"{bridge_obj.engine_url}/v1/live/listen_feed",
                                            data=raw_pcm,
                                            headers={"Content-Type": "application/octet-stream"},
                                            timeout=aiohttp.ClientTimeout(total=1.2),
                                        ):
                                            pass
                                except Exception:
                                    pass

                            asyncio.create_task(_post_listen())
                    except Exception:
                        pass
        elif guarded:
            state["listen_buf"].clear()

        # Pillar 4: Periodic <=1 Hz CPU presence tracking on fresh webcam frame (0% GPU).
        if (now_m - float(state.get("last_presence_cam_at") or 0.0)) >= 1.0:
            raw_cam = str(getattr(bridge_obj, "_latest_cam_b64", "") or "")
            cam_at = float(getattr(bridge_obj, "_latest_cam_at", 0.0) or 0.0)
            if raw_cam and (time.time() - cam_at) <= 5.0:
                state["last_presence_cam_at"] = now_m
                try:
                    from halolive.mind.capabilities import load_capabilities
                    from halolive.video.presence_tracker import get_presence_tracker

                    pres_cfg = load_capabilities().get("presence") or {}
                    if pres_cfg.get("visual_presence", True):
                        asyncio.create_task(
                            asyncio.to_thread(
                                get_presence_tracker().observe_frame,
                                raw_cam,
                                frame_b64=raw_cam,
                                allow_npu_glance=bool(pres_cfg.get("ambient_npu_glance", True)),
                            )
                        )
                except Exception:
                    pass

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
        memory.keep_unfinished()
        await orig_barge_in(reason=reason)
        lat["barge_in_ms"] = round((time.monotonic() - tb0) * 1000.0, 1)
        try:
            await orig_broadcast({"type": "assistant.barge_in", "reason": reason})
        except Exception:
            pass

    async def _logged_broadcast(payload: dict[str, Any]) -> None:
        memory.observe(payload)
        ev_type = payload.get("type")
        vad = getattr(bridge_obj, "vad", None)
        out_payload = payload
        if ev_type == "user.speech_start":
            _cancel_hold()
            try:
                from halolive.engine.prosody import get_backchannel_controller

                get_backchannel_controller().on_speech_start()
            except Exception:
                pass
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


_UI_DIR = Path(__file__).with_name("ui")


def _load_ui_asset(filename: str) -> str:
    return (_UI_DIR / filename).read_text(encoding="utf-8")


def _load_studio_overlay_js() -> str:
    """Assemble ordered frontend overlay modules inside one shared closure."""
    mod_dir = _UI_DIR / "modules"
    mod_files = sorted(mod_dir.glob("*.js")) if mod_dir.is_dir() else []
    if mod_files:
        parts = [p.read_text(encoding="utf-8") for p in mod_files]
        return "<script>\n(() => {\n" + "".join(parts) + "})();\n</script>"
    return _load_ui_asset("studio_overlay.js")


_PIP_ENHANCE_CSS = _load_ui_asset("studio_overlay.css")
_PIP_ENHANCE_JS = _load_studio_overlay_js()

_TS_HTTPS_CACHE: dict[str, Any] = {"ts": 0.0, "url": ""}
_TS_URL_RE = re.compile(r"https://[A-Za-z0-9.-]+\.ts\.net(?::\d+)?")


def _parse_tailscale_serve_url(output: str) -> str:
    """Extract and normalize the first Tailscale Serve HTTPS URL from CLI output."""
    m = _TS_URL_RE.search(str(output or ""))
    if not m:
        return ""
    return m.group(0).rstrip("/") + "/"


def _detect_tailscale_https_url(ttl_s: float = 60.0) -> str:
    """Return the active Tailscale HTTPS URL (env override or cached `tailscale serve status`)."""
    env_url = os.environ.get("HALOLIVE_HTTPS_URL", "").strip()
    if env_url:
        return env_url.rstrip("/") + "/"
    now = time.monotonic()
    if now - float(_TS_HTTPS_CACHE.get("ts") or 0.0) < ttl_s:
        return str(_TS_HTTPS_CACHE.get("url") or "")
    detected = ""
    try:
        proc = subprocess.run(
            ["tailscale", "serve", "status"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if proc.returncode == 0:
            detected = _parse_tailscale_serve_url(proc.stdout)
    except Exception:
        detected = ""
    _TS_HTTPS_CACHE["ts"] = now
    _TS_HTTPS_CACHE["url"] = detected
    return detected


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

_STRIX_SYNCED_WIRE_FN = _load_ui_asset("synced_wire.js")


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
    out = out.replace(
        'const talkHere = () => (S.health?.https_port ? `https://${window.location.hostname}:${S.health.https_port}/` : "");',
        'const talkHere = () => (S.health?.https_url || (S.health?.https_port ? `https://${window.location.hostname}:${S.health.https_port}/` : ""));',
    )
    out = out.replace(_UPSTREAM_WIRE_FN, _STRIX_SYNCED_WIRE_FN)
    out = out.replace(_UPSTREAM_WIRE_FN.replace("\n", "\r\n"), _STRIX_SYNCED_WIRE_FN)
    if "</head>" in out and "manifest.webmanifest" not in out:
        pwa_head = (
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n'
            '<meta name="theme-color" content="#0b0f19">\n'
            '<meta name="apple-mobile-web-app-capable" content="yes">\n'
            '<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">\n'
            '<link rel="manifest" href="/manifest.webmanifest">\n'
        )
        out = out.replace("</head>", pwa_head + "</head>", 1)
    if "</style>" in out and "pip-custom" not in out:
        out = out.replace("</style>", _PIP_ENHANCE_CSS + "</style>", 1)
    if "</body>" in out and "strixlive.pip.v1" not in out:
        out = out.replace("</body>", _PIP_ENHANCE_JS + "</body>", 1)
    return out


_STRIX_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
    '<rect width="128" height="128" rx="28" fill="#0b0f19"/>'
    '<circle cx="64" cy="64" r="38" fill="none" stroke="#38bdf8" stroke-width="8"/>'
    '<circle cx="64" cy="64" r="16" fill="#34d399"/></svg>'
)


def _load_access_token() -> str:
    env_tok = os.environ.get("HALOLIVE_ACCESS_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_path = Path.home() / ".config" / "halolive" / "access.token"
    if tok_path.is_file():
        try:
            return tok_path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    return ""


def _is_loopback_request(request: Any) -> bool:
    fwd = str(request.headers.get("X-Forwarded-For") or "").strip()
    if fwd:
        first_ip = fwd.split(",", 1)[0].strip()
        if first_ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            return False
    peer = str(getattr(request, "remote", "") or "").strip()
    return peer in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost")


def _request_has_valid_token(request: Any, expected: str) -> bool:
    import hmac

    auth = str(request.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        cand = auth[7:].strip()
        if hmac.compare_digest(cand, expected):
            return True
    cookie_tok = str(request.cookies.get("strix_auth") or "").strip()
    if cookie_tok and hmac.compare_digest(cookie_tok, expected):
        return True
    q_tok = str(request.query.get("token") or "").strip()
    if q_tok and hmac.compare_digest(q_tok, expected):
        return True
    return False


_AUTH_LOGIN_HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>StrixLive Access</title>
<style>body{background:#0b0f19;color:#e2e8f0;font:15px/1.5 system-ui,sans-serif;display:grid;place-items:center;min-height:100vh;margin:0}
form{background:#111827;border:1px solid #334155;padding:24px;border-radius:14px;width:min(360px,90vw)}
input{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:8px;border:1px solid #475569;background:#0b1222;color:#fff;margin:12px 0}
button{width:100%;padding:10px;border-radius:8px;border:0;background:#0ea5e9;color:#fff;font-weight:600;cursor:pointer}</style></head>
<body><form method="GET" action="/"><h3>StrixLive Remote Access</h3><p>Enter your StrixLive access token to continue.</p>
<input type="password" name="token" placeholder="Access token" required autofocus>
<button type="submit">Unlock Studio</button></form></body></html>"""


def _install_strixlive_branding(app: Any, sparklive_root: Path, *, engine_url: str = "") -> None:
    if getattr(app, "_strixlive_branding_installed", False):
        return
    from aiohttp import web

    index_path = sparklive_root / "web" / "index.html"
    proxy_base = engine_url.rstrip("/")
    screen_box = app.setdefault("_halolive_screen_box", {})
    app.setdefault("_halolive_runtime", {"local_cam": None, "av_mgr": None, "feeders": []})

    def _get_av_mgr(app_obj: Any) -> Any:
        rt = app_obj.get("_halolive_runtime") or {}
        return rt.get("av_mgr") or app_obj.get("_halolive_av_mgr")

    def _get_cam(app_obj: Any) -> Any:
        mgr = _get_av_mgr(app_obj)
        if mgr is not None:
            return mgr.camera
        rt = app_obj.get("_halolive_runtime") or {}
        return rt.get("local_cam") if rt.get("local_cam") is not None else app_obj.get("_halolive_local_cam")

    @web.middleware
    async def _branding_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
        if request.method == "GET" and request.path == "/manifest.webmanifest":
            return web.Response(
                text=_load_ui_asset("manifest.json"),
                content_type="application/manifest+json",
                headers={"Cache-Control": "no-store"},
            )
        if request.method == "GET" and request.path == "/sw.js":
            return web.Response(
                text=_load_ui_asset("sw.js"),
                content_type="application/javascript",
                headers={"Cache-Control": "no-store"},
            )
        if request.method == "GET" and request.path == "/icon.svg":
            return web.Response(
                text=_STRIX_ICON_SVG,
                content_type="image/svg+xml",
                headers={"Cache-Control": "public, max-age=86400"},
            )

        expected_tok = _load_access_token()
        if expected_tok and request.path != "/health" and not _is_loopback_request(request):
            if not _request_has_valid_token(request, expected_tok):
                if request.method == "GET" and request.path in ("/", "/index.html"):
                    return web.Response(status=401, text=_AUTH_LOGIN_HTML, content_type="text/html")
                return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
            q_tok = str(request.query.get("token") or "").strip()
            if q_tok and request.method == "GET" and request.path in ("/", "/index.html"):
                clean_target = str(request.path or "/")
                redir = web.HTTPFound(clean_target)
                redir.set_cookie("strix_auth", expected_tok, httponly=True, samesite="Lax", max_age=86400 * 14)
                raise redir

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
                        https_url = _detect_tailscale_https_url()
                        if https_url:
                            data["https_url"] = https_url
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
            rt = request.app.get("_halolive_runtime")
            if isinstance(rt, dict):
                rt["local_cam"] = mgr.camera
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
        if request.method == "GET" and request.path == "/v1/local/camera/controls":
            from halolive.local_av import list_v4l2_cameras, list_v4l2_controls

            cam = _get_cam(request.app)
            req_dev = str(request.query.get("device") or "").strip()
            if not req_dev:
                req_dev = cam.device if cam is not None else ""
            if not req_dev:
                cams = await asyncio.to_thread(list_v4l2_cameras)
                req_dev = cams[0]["id"] if cams else ""
            if not req_dev:
                return web.json_response({"ok": False, "device": None, "controls": [], "error": "No local V4L2 camera detected"})
            try:
                ctrls = await asyncio.to_thread(list_v4l2_controls, req_dev)
            except ValueError as exc:
                return web.json_response({"ok": False, "device": req_dev, "controls": [], "error": str(exc)}, status=400)
            return web.json_response({"ok": True, "device": req_dev, "controls": ctrls})
        if request.method == "POST" and request.path == "/v1/local/camera/controls":
            from halolive.local_av import apply_v4l2_controls, list_v4l2_cameras

            try:
                body = await request.json()
            except Exception:
                body = {}
            if not isinstance(body, dict):
                body = {}
            cam = _get_cam(request.app)
            req_dev = str(body.get("device") or "").strip() or (cam.device if cam is not None else "")
            if not req_dev:
                cams = await asyncio.to_thread(list_v4l2_cameras)
                req_dev = cams[0]["id"] if cams else ""
            if not req_dev:
                return web.json_response({"ok": False, "error": "No local V4L2 camera detected"}, status=400)
            values = body.get("controls") if isinstance(body.get("controls"), dict) else {}
            try:
                res = await asyncio.to_thread(apply_v4l2_controls, req_dev, values)
            except ValueError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)
            return web.json_response(res)
        if request.method == "POST" and request.path == "/v1/local/camera/controls/reset":
            from halolive.local_av import list_v4l2_cameras, reset_v4l2_controls

            try:
                body = await request.json()
            except Exception:
                body = {}
            if not isinstance(body, dict):
                body = {}
            cam = _get_cam(request.app)
            req_dev = str(body.get("device") or "").strip() or (cam.device if cam is not None else "")
            if not req_dev:
                cams = await asyncio.to_thread(list_v4l2_cameras)
                req_dev = cams[0]["id"] if cams else ""
            if not req_dev:
                return web.json_response({"ok": False, "error": "No local V4L2 camera detected"}, status=400)
            try:
                res = await asyncio.to_thread(reset_v4l2_controls, req_dev)
            except ValueError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)
            return web.json_response(res)
        if request.method == "POST" and request.path == "/v1/local/mic/test":
            from halolive.local_av import record_host_mic_wav

            try:
                body = await request.json()
            except Exception:
                body = {}
            if not isinstance(body, dict):
                body = {}
            dev = str(body.get("device") or "").strip()
            dur = float(body.get("duration_s") or 3.0)
            if not dev:
                return web.json_response({"ok": False, "error": "device is required"}, status=400)
            try:
                wav_bytes = await asyncio.to_thread(record_host_mic_wav, dev, dur)
            except ValueError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=500)
            return web.Response(
                body=wav_bytes,
                content_type="audio/wav",
                headers={"Cache-Control": "no-store"},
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
        if request.method == "POST" and request.path == "/v1/local/screen/frame":
            try:
                body = await request.json()
            except Exception:
                body = {}
            if not isinstance(body, dict):
                body = {}
            img_b64 = str(body.get("image_b64") or "").strip()
            if not img_b64:
                return web.json_response({"ok": False, "error": "image_b64 is required"}, status=400)
            if "," in img_b64 and img_b64.startswith("data:"):
                img_b64 = img_b64.split(",", 1)[1]
            frame_info = {
                "image_b64": img_b64,
                "active_app": str(body.get("active_app") or "")[:120],
                "window_title": str(body.get("window_title") or "")[:200],
                "ts": time.time(),
            }
            screen_box.clear()
            screen_box.update(frame_info)
            return web.json_response({"ok": True, "bytes": len(img_b64), "ts": round(frame_info["ts"], 2)})
        if request.method == "GET" and request.path == "/v1/local/screen/status":
            box = screen_box
            age = (time.time() - float(box["ts"])) if box.get("ts") else None
            return web.json_response(
                {
                    "ok": True,
                    "has_frame": bool(box.get("image_b64")) and age is not None and age <= 20.0,
                    "age_s": round(age, 1) if age is not None else None,
                    "active_app": box.get("active_app") or "",
                    "window_title": box.get("window_title") or "",
                }
            )
        if proxy_base and (
            request.path.startswith("/v1/memory/")
            or request.path.startswith("/v1/motion/v2/")
            or request.path.startswith("/v1/capabilities")
            or request.path.startswith("/v1/tutor/")
            or request.path.startswith("/v1/stage/")
            or request.path.startswith("/v1/dispatch/")
            or request.path.startswith("/v1/vbd/")
            or request.path.startswith("/v1/proactive/")
            or request.path.startswith("/v1/wake/")
            or request.path.startswith("/v1/personal/")
            or request.path.startswith("/v1/connectors")
            or request.path.startswith("/v1/npu/")
            or request.path.startswith("/v1/presence/")
            or request.path.startswith("/v1/video/")
            or request.path in ("/v1/live/voice_ref", "/v1/live/listen_feed", "/v1/images/generations")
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
                rt = _app.get("_halolive_runtime")
                if isinstance(rt, dict):
                    rt["av_mgr"] = av_mgr
                    rt["local_cam"] = av_mgr.camera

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
            bridge_obj._halolive_screen_box = app.setdefault("_halolive_screen_box", {})
            _install_cascade_hooks(bridge_obj, hub, latency_box=latency_box)

            async def _start_feeders(_app: Any) -> None:
                loop = asyncio.get_running_loop()
                feeders, av_mgr = start_local_av_if_enabled(bridge_obj, loop)
                rt = _app.get("_halolive_runtime")
                if isinstance(rt, dict):
                    rt["av_mgr"] = av_mgr
                    rt["local_cam"] = av_mgr.camera
                    rt["feeders"] = feeders

            async def _stop_feeders(_app: Any) -> None:
                rt = _app.get("_halolive_runtime") or {}
                for feeder in rt.get("feeders") or _app.get("_halolive_local_feeders") or ():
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
