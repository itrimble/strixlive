# SPDX-License-Identifier: Apache-2.0
"""3D Gaussian Splatting (3DGS) / external head renderer bridge & video backend catalog.

Implements StrixLive's ``VideoBlockRunner`` protocol so an external 3DGS talking-head
renderer (e.g. FlashAvatar, GaussianTalker, LAM, or a local ROCm/Vulkan splat rasterizer
exposed at ``HALOLIVE_GS3D_URL``) can emit 10-frame (400 ms) 512x512 RGB24 blocks straight
into StrixLive's 25 fps SAL1 WebRTC pipeline with zero gateway changes.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from halolive.video.avatarforcing import DEFAULT_BLOCK_FRAMES, DEFAULT_IMAGE_SIZE


@dataclass
class GS3DBlockStats:
    block_idx: int
    frames: int
    total_s: float
    fps: float
    backend: str = "gs3d_bridge"


def gs3d_endpoint_url() -> str:
    return os.environ.get("HALOLIVE_GS3D_URL", "").strip().rstrip("/")


def probe_gs3d_bridge(*, timeout_s: float = 1.5) -> dict[str, Any]:
    """Probe an optional local 3DGS renderer sidecar without blocking startup."""
    url = gs3d_endpoint_url()
    if not url:
        return {
            "configured": False,
            "reachable": False,
            "url": None,
            "note": "Set HALOLIVE_GS3D_URL=http://127.0.0.1:<port> to attach a local 3DGS renderer.",
        }
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(f"{url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        return {
            "configured": True,
            "reachable": True,
            "url": url,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "remote": info,
        }
    except Exception as exc:
        return {
            "configured": True,
            "reachable": False,
            "url": url,
            "error": f"{type(exc).__name__}: {exc}",
        }


class GS3DExternalRunner:
    """``VideoBlockRunner`` bridge to a local 3DGS talking-head rasterizer service."""

    def __init__(
        self,
        *,
        endpoint_url: str | None = None,
        block_frames: int = DEFAULT_BLOCK_FRAMES,
        image_size: int = DEFAULT_IMAGE_SIZE,
        timeout_s: float = 4.0,
    ) -> None:
        self.endpoint_url = (endpoint_url or gs3d_endpoint_url()).rstrip("/")
        self.block_frames = int(block_frames)
        self.image_size = int(image_size)
        self.timeout_s = float(timeout_s)
        self._last_frame = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)

    def encode_audio_16k(self, pcm_16k: np.ndarray) -> np.ndarray:
        """Pass-through audio block packing -> ``[1, T, 640]`` 25 fps raw waveform frames."""
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        spf = 640
        n_frames = max(1, (arr.size + spf - 1) // spf)
        padded = np.zeros(n_frames * spf, dtype=np.float32)
        padded[: arr.size] = arr
        return padded.reshape(1, n_frames, spf)

    def silence_slice(self, phase: int, length: int) -> tuple[np.ndarray, int]:
        return np.zeros((1, int(length), 640), dtype=np.float32), (phase + int(length)) % 125

    def step_block(
        self,
        avatar_wa_10: Any,
        *,
        block_idx: int = 0,
        sync_timing: bool = False,
        **_extra: Any,
    ) -> tuple[np.ndarray, GS3DBlockStats]:
        del sync_timing
        t0 = time.perf_counter()
        if not self.endpoint_url:
            raise RuntimeError("HALOLIVE_GS3D_URL is not configured")
        audio_arr = np.asarray(avatar_wa_10, dtype=np.float32).reshape(-1)
        payload = {
            "block_idx": int(block_idx),
            "frames": self.block_frames,
            "size": self.image_size,
            "pcm16k_f32_b64": base64.b64encode(audio_arr.tobytes()).decode("ascii"),
        }
        req = urllib.request.Request(
            f"{self.endpoint_url}/v1/render_block",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read()
        expected = self.block_frames * self.image_size * self.image_size * 3
        if len(raw) != expected:
            raise ValueError(f"3DGS bridge returned {len(raw)} bytes, expected {expected}")
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(
            self.block_frames, self.image_size, self.image_size, 3
        ).copy()
        self._last_frame = rgb[-1]
        dt = max(1e-6, time.perf_counter() - t0)
        return rgb, GS3DBlockStats(
            block_idx=block_idx,
            frames=self.block_frames,
            total_s=round(dt, 4),
            fps=round(self.block_frames / dt, 2),
        )


def video_backends_catalog(active_backend: str = "avatarforcing") -> dict[str, Any]:
    """Return structured status of all talking-head video backends (2D diffusion + 3DGS bridge)."""
    from halolive.video.avatarforcing import default_weights_dir

    af_dir = default_weights_dir()
    af_ready = os.path.isfile(os.path.join(af_dir, "flow_transformer.pth"))
    gs3d = probe_gs3d_bridge(timeout_s=0.4)
    return {
        "ok": True,
        "active": active_backend,
        "backends": [
            {
                "id": "avatarforcing",
                "name": "AvatarForcing (25 fps + Reactive Listening)",
                "resolution": "512x512 (+ client WebGL CAS)",
                "ready": af_ready,
                "reactive_listening": True,
                "amd_verified": False,
            },
            {
                "id": "flashhead_lite",
                "name": "SoulX-FlashHead-Lite (2-step)",
                "resolution": "512x512",
                "ready": False,
                "reactive_listening": False,
                "amd_verified": False,
            },
            {
                "id": "gs3d_bridge",
                "name": "3DGS Talking-Head Bridge (External ROCm/Vulkan)",
                "resolution": "1024x1024+ native (512x512 SAL1 stream)",
                "ready": bool(gs3d.get("reachable")),
                "configured": bool(gs3d.get("configured")),
                "bridge": gs3d,
                "amd_verified": False,
            },
        ],
        "amd_verified": False,
    }
