# SPDX-License-Identifier: Apache-2.0
"""Always-on local V4L2 camera and opt-in ALSA microphone feeders for StrixLive on strix1."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable


class LocalCameraFeeder:
    """Continuously captures MJPEG frames from a V4L2 device (/dev/video0), caches latest JPEG, and feeds AI vision."""

    def __init__(
        self,
        *,
        device: str = "/dev/video0",
        interval_s: float = 1.5,
        preview_fps: float = 30.0,
        width: int = 640,
        height: int = 480,
        vision_size: tuple[int, int] = (320, 240),
        input_format: str = "mjpeg",
        framerate: str = "30",
        warmup_frames: int = 8,
        on_frame: Callable[[str], None] | None = None,
    ) -> None:
        self.device = device
        self.interval_s = max(0.25, float(interval_s))
        self.preview_interval_s = 1.0 / max(0.5, float(preview_fps))
        self.width = int(width)
        self.height = int(height)
        self.vision_size = vision_size
        self.input_format = (input_format or "mjpeg").strip()
        self.framerate = str(framerate or "30").strip()
        self.warmup_frames = max(0, int(warmup_frames))
        self.on_frame = on_frame
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def v4l2_options(self) -> dict[str, str]:
        return {
            "input_format": self.input_format,
            "video_size": f"{self.width}x{self.height}",
            "framerate": self.framerate,
        }

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    @property
    def frame_seq(self) -> int:
        with self._lock:
            return self._frame_seq

    def is_stopped(self) -> bool:
        return self._stop.is_set()

    def _publish_jpeg(self, raw: bytes) -> None:
        with self._frame_cond:
            self._latest_jpeg = raw
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def wait_next_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._frame_cond:
            if self._frame_seq == last_seq and not self._stop.is_set():
                self._frame_cond.wait(timeout=timeout)
            if self._stop.is_set():
                return (self._frame_seq, None)
            return (self._frame_seq, self._latest_jpeg)

    @staticmethod
    def _extract_complete_jpeg(raw: bytes) -> bytes | None:
        if (
            len(raw) >= 4
            and raw[:2] == b"\xff\xd8"
            and raw[-2:] == b"\xff\xd9"
            and b"\xff\xc4" in raw
        ):
            return raw
        soi = raw.find(b"\xff\xd8")
        eoi = raw.rfind(b"\xff\xd9")
        if soi >= 0 and eoi > soi + 2 and b"\xff\xc4" in raw[soi : eoi + 2]:
            return raw[soi : eoi + 2]
        return None

    def _open_v4l2(self) -> Any:
        import av

        try:
            subprocess.run(
                ["v4l2-ctl", "-d", self.device, "-c", "exposure_dynamic_framerate=0"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            )
        except Exception:
            pass
        try:
            return av.open(self.device, format="v4l2", options=self.v4l2_options())
        except Exception:
            return av.open(self.device, format="v4l2")

    def capture_one_jpeg_b64(self) -> str:
        from PIL import ImageOps

        with self._open_v4l2() as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx < self.warmup_frames:
                    continue
                img = ImageOps.fit(
                    frame.to_image().convert("RGB"),
                    (self.width, self.height),
                )
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                raw = buf.getvalue()
                self._publish_jpeg(raw)
                return base64.b64encode(raw).decode("ascii")
        raise RuntimeError(f"No video frame decoded from {self.device}")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="halolive-local-cam"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run_loop(self) -> None:
        from PIL import Image, ImageOps

        while not self._stop.is_set():
            try:
                with self._open_v4l2() as container:
                    last_preview = 0.0
                    last_vision = 0.0
                    for idx, packet in enumerate(container.demux(video=0)):
                        if self._stop.is_set():
                            return
                        if packet.size <= 0 or idx < self.warmup_frames:
                            continue
                        now = time.monotonic()
                        need_preview = (now - last_preview) >= self.preview_interval_s
                        need_vision = (
                            self.on_frame is not None and (now - last_vision) >= self.interval_s
                        )
                        if not need_preview and not need_vision:
                            continue
                        raw_jpg = self._extract_complete_jpeg(bytes(packet))
                        if raw_jpg is not None:
                            if need_preview:
                                last_preview = now
                                self._publish_jpeg(raw_jpg)
                            if need_vision and self.on_frame is not None:
                                last_vision = now
                                with Image.open(io.BytesIO(raw_jpg)) as src_img:
                                    vimg = ImageOps.fit(src_img.convert("RGB"), self.vision_size)
                                vbuf = io.BytesIO()
                                vimg.save(vbuf, format="JPEG", quality=80)
                                self.on_frame(base64.b64encode(vbuf.getvalue()).decode("ascii"))
                        else:
                            frames = packet.decode()
                            if not frames:
                                continue
                            rgb = frames[-1].to_image().convert("RGB")
                            if need_preview:
                                last_preview = now
                                pimg = (
                                    rgb
                                    if (rgb.width, rgb.height) == (self.width, self.height)
                                    else ImageOps.fit(rgb, (self.width, self.height))
                                )
                                pbuf = io.BytesIO()
                                pimg.save(pbuf, format="JPEG", quality=80)
                                self._publish_jpeg(pbuf.getvalue())
                            if need_vision and self.on_frame is not None:
                                last_vision = now
                                vimg = ImageOps.fit(rgb, self.vision_size)
                                vbuf = io.BytesIO()
                                vimg.save(vbuf, format="JPEG", quality=80)
                                self.on_frame(base64.b64encode(vbuf.getvalue()).decode("ascii"))
            except Exception:
                self._stop.wait(timeout=min(3.0, self.interval_s))


class LocalMicFeeder:
    """Streams 16 kHz mono s16le PCM from ALSA `arecord` into on_pcm16k(pcm_bytes)."""

    def __init__(
        self,
        *,
        device: str = "plughw:2,0",
        chunk_bytes: int = 3200,
        on_pcm16k: Callable[[bytes], None] | None = None,
    ) -> None:
        self.device = device
        self.chunk_bytes = max(320, int(chunk_bytes))
        self.on_pcm16k = on_pcm16k
        self._stop = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    def arecord_cmd(self) -> list[str]:
        return [
            "arecord",
            "-q",
            "-D",
            self.device,
            "-f",
            "S16_LE",
            "-r",
            "16000",
            "-c",
            "1",
            "-t",
            "raw",
        ]

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="halolive-local-mic"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                proc = subprocess.Popen(
                    self.arecord_cmd(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                self._proc = proc
                assert proc.stdout is not None
                while not self._stop.is_set():
                    data = proc.stdout.read(self.chunk_bytes)
                    if not data:
                        break
                    if self.on_pcm16k is not None:
                        self.on_pcm16k(data)
            except Exception:
                self._stop.wait(timeout=2.0)
            finally:
                if self._proc is not None and self._proc.poll() is None:
                    self._proc.terminate()
                self._proc = None


def _is_video_capture_info(info_text: str) -> bool:
    section = info_text.split("Device Caps", 1)[1] if "Device Caps" in info_text else info_text
    section = section.split("Media Driver Info", 1)[0]
    return "Video Capture" in section


def list_v4l2_cameras(sys_dir: Path | None = None) -> list[dict[str, str]]:
    """Discover local V4L2 video capture nodes (filtering metadata-only nodes)."""
    base = sys_dir or Path("/sys/class/video4linux")
    if not base.is_dir():
        return []
    entries: list[tuple[int, Path]] = []
    for p in base.iterdir():
        m = re.fullmatch(r"video(\d+)", p.name)
        if m:
            entries.append((int(m.group(1)), p))
    entries.sort(key=lambda x: x[0])
    out: list[dict[str, str]] = []
    for idx, entry in entries:
        dev = f"/dev/video{idx}"
        if not Path(dev).exists():
            continue
        try:
            raw_name = (entry / "name").read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            raw_name = ""
        name = raw_name or f"Video {idx}"
        try:
            proc = subprocess.run(
                ["v4l2-ctl", "-d", dev, "--info"],
                check=False,
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if proc.returncode == 0 and proc.stdout and not _is_video_capture_info(proc.stdout):
                continue
        except Exception:
            pass
        out.append({"id": dev, "name": name, "label": f"{name} ({dev})"})
    return out


_ARECORD_RE = re.compile(
    r"card\s+(\d+):\s*[^\[]+\[([^\]]+)\],\s*device\s+(\d+):\s*[^\[]+\[([^\]]+)\]"
)


def parse_arecord_l(text: str) -> list[dict[str, str]]:
    """Parse `arecord -l` output into ALSA plughw capture device descriptors."""
    out: list[dict[str, str]] = []
    for line in (text or "").splitlines():
        m = _ARECORD_RE.search(line)
        if not m:
            continue
        card, card_name, dev_idx, dev_name = m.groups()
        card_name = card_name.strip()
        dev_name = dev_name.strip()
        dev_id = f"plughw:{card},{dev_idx}"
        out.append(
            {
                "id": dev_id,
                "name": card_name,
                "label": f"{card_name} — {dev_name} ({dev_id})",
            }
        )
    return out


def list_alsa_mics() -> list[dict[str, str]]:
    """Discover local ALSA capture devices via `arecord -l`."""
    try:
        proc = subprocess.run(
            ["arecord", "-l"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except Exception:
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []
    return parse_arecord_l(proc.stdout)


class LocalAVManager:
    """Coordinates runtime selection of host V4L2 cameras, ALSA mics, and vision routing."""

    def __init__(
        self,
        bridge_obj: Any,
        loop: asyncio.AbstractEventLoop | None,
        *,
        interval_s: float = 1.5,
        camera_discover: Callable[[], list[dict[str, str]]] | None = None,
        mic_discover: Callable[[], list[dict[str, str]]] | None = None,
    ) -> None:
        self.bridge = bridge_obj
        self.loop = loop
        self.interval_s = max(0.25, float(interval_s))
        self._discover_cameras = camera_discover or list_v4l2_cameras
        self._discover_mics = mic_discover or list_alsa_mics
        self._lock = threading.Lock()
        self.camera: LocalCameraFeeder | None = None
        self.mic: LocalMicFeeder | None = None
        self.camera_device: str | None = None
        self.mic_device: str | None = None
        self.vision_source: str = "auto"
        self.browser_cam_active: bool = False

    def _send_host_frame(self, b64: str) -> None:
        with self._lock:
            route = self.vision_source
            browser_on = self.browser_cam_active
        if route == "browser" or (route == "auto" and browser_on):
            return
        if self.loop is not None and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.bridge.ingest_camera_frame(b64), self.loop)

    def _send_host_pcm(self, pcm: bytes) -> None:
        if self.loop is not None and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.bridge.ingest_mic_pcm16k(pcm), self.loop)

    def select(
        self,
        *,
        camera: str | None = None,
        mic: str | None = None,
        vision_source: str | None = None,
        browser_cam_active: bool | None = None,
        start_feeders: bool = True,
    ) -> dict[str, Any]:
        old_cam: LocalCameraFeeder | None = None
        old_mic: LocalMicFeeder | None = None
        new_cam: LocalCameraFeeder | None = None
        new_mic: LocalMicFeeder | None = None

        with self._lock:
            if vision_source in ("auto", "host", "browser"):
                self.vision_source = str(vision_source)
            if browser_cam_active is not None:
                self.browser_cam_active = bool(browser_cam_active)

            if camera is not None:
                cam_req = camera.strip()
                if cam_req in ("", "off", "none", "browser"):
                    old_cam = self.camera
                    self.camera = None
                    self.camera_device = None
                elif cam_req != self.camera_device or self.camera is None or self.camera.is_stopped():
                    old_cam = self.camera
                    new_cam = LocalCameraFeeder(
                        device=cam_req,
                        interval_s=self.interval_s,
                        on_frame=self._send_host_frame,
                    )
                    self.camera = new_cam
                    self.camera_device = cam_req

            if mic is not None:
                mic_req = mic.strip()
                if mic_req in ("", "off", "none", "browser"):
                    old_mic = self.mic
                    self.mic = None
                    self.mic_device = None
                elif mic_req != self.mic_device or self.mic is None:
                    old_mic = self.mic
                    new_mic = LocalMicFeeder(device=mic_req, on_pcm16k=self._send_host_pcm)
                    self.mic = new_mic
                    self.mic_device = mic_req

        if old_cam is not None:
            old_cam.stop()
        if old_mic is not None:
            old_mic.stop()
        if start_feeders:
            if new_cam is not None:
                new_cam.start()
            if new_mic is not None:
                new_mic.start()
        return self.status()

    def status(self) -> dict[str, Any]:
        cameras = self._discover_cameras()
        mics = self._discover_mics()
        with self._lock:
            cam = self.camera
            cam_dev = self.camera_device
            mic_dev = self.mic_device
            vision_src = self.vision_source
            browser_cam = self.browser_cam_active
        cam_label = next((c["label"] for c in cameras if c["id"] == cam_dev), cam_dev)
        mic_label = next((m["label"] for m in mics if m["id"] == mic_dev), mic_dev)
        return {
            "ok": True,
            "cameras": cameras,
            "mics": mics,
            "active_camera": cam_dev if cam is not None else None,
            "active_camera_label": cam_label if cam is not None else None,
            "active_mic": mic_dev if self.mic is not None else None,
            "active_mic_label": mic_label if self.mic is not None else None,
            "vision_source": vision_src,
            "browser_cam_active": browser_cam,
            "has_frame": bool(cam is not None and cam.latest_jpeg() is not None),
            "framerate": cam.framerate if cam is not None else None,
            "frame_seq": cam.frame_seq if cam is not None else 0,
        }

    def stop(self) -> None:
        with self._lock:
            cam = self.camera
            mic = self.mic
            self.camera = None
            self.mic = None
            self.camera_device = None
            self.mic_device = None
        if cam is not None:
            cam.stop()
        if mic is not None:
            mic.stop()


def start_local_av_if_enabled(
    bridge_obj: Any, loop: asyncio.AbstractEventLoop
) -> tuple[list[Any], LocalAVManager]:
    """Start LocalAVManager with always-on host camera (when available & HALOLIVE_LOCAL_CAM!=0) and optional ALSA mic."""
    interval_s = float(os.environ.get("HALOLIVE_LOCAL_CAM_INTERVAL_S", "1.5") or "1.5")
    mgr = LocalAVManager(bridge_obj, loop, interval_s=interval_s)

    cam_mode = os.environ.get("HALOLIVE_LOCAL_CAM", "auto").strip().lower() or "auto"
    cam_dev = os.environ.get("HALOLIVE_LOCAL_CAM_DEV", "/dev/video0").strip() or "/dev/video0"
    want_cam = cam_mode in ("1", "true", "on", "yes") or (
        cam_mode == "auto" and Path(cam_dev).exists()
    )
    want_mic = os.environ.get("HALOLIVE_LOCAL_MIC", "0").strip() == "1"
    mic_dev = os.environ.get("HALOLIVE_LOCAL_MIC_DEV", "plughw:2,0").strip() or "plughw:2,0"

    mgr.select(
        camera=cam_dev if want_cam else None,
        mic=mic_dev if want_mic else None,
    )
    return [mgr], mgr
