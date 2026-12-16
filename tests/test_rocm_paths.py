# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the ROCm voice, ears, and FlashHead descriptions."""

from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from halolive.engine.audio import chunks_from_pcm, resample_linear
from halolive.engine.backends import RocmBackend
from halolive.engine.hip_nemo import driver_probe_as_import_error
from halolive.engine.interface import SAMPLES_PER_FRAME, unpack_sal1
from halolive.engine.server import serve
from halolive.video.flashhead import FLASHHEAD_SPEC


def test_cuda_graph_probe_becomes_import_error():
    class DynamicLibNotFoundError(Exception):
        pass

    converted = driver_probe_as_import_error(DynamicLibNotFoundError("libcuda.so.1: NVIDIA display driver"))
    assert isinstance(converted, ImportError)
    assert "while loops" in str(converted)


def test_pcm_chunks_stay_unverified_and_cap_at_24_frames():
    frame_bytes = SAMPLES_PER_FRAME * 2
    pcm = b"\x00\x01" * (SAMPLES_PER_FRAME * 30)
    chunks = chunks_from_pcm(pcm, backend="rocm", note="test")
    assert len(chunks) == 2
    assert chunks[0].n_frames == 24
    assert chunks[1].n_frames == 6
    assert chunks[0].lip_sync is False
    assert chunks[0].amd_verified is False
    flags, rgb, audio = unpack_sal1(chunks[0].sal1)
    assert flags == 1
    assert len(rgb) == 512 * 512 * 3 * 24
    assert len(audio) == frame_bytes * 24


def test_resample_keeps_a_constant_signal():
    out = resample_linear([0.5, 0.5, 0.5, 0.5], 4, 8)
    assert len(out) == 8
    assert all(abs(sample - 0.5) < 1e-6 for sample in out)


def test_flashhead_default_is_the_apache_pro_checkpoint():
    assert FLASHHEAD_SPEC["repo"] == "Soul-AILab/SoulX-FlashHead-1_3B"
    assert FLASHHEAD_SPEC["variant"] == "pro"
    assert FLASHHEAD_SPEC["dit"] == "Model_Pro/diffusion_pytorch_model.safetensors"
    assert FLASHHEAD_SPEC["vae"] == "VAE_Wan/Wan2.1_VAE.pth"
    assert FLASHHEAD_SPEC["license"]["vae_ltx"].startswith("OpenRAIL-M")
    assert FLASHHEAD_SPEC["license"]["vae_wan"] == "Apache-2.0"
    assert FLASHHEAD_SPEC["amd_verified"] is False
    assert FLASHHEAD_SPEC["measured_on_amd"] is False
    assert FLASHHEAD_SPEC["frames_requested"] == 24
    assert "6.03 GB" in FLASHHEAD_SPEC["download"]["dit"]


def test_unreachable_mind_on_rocm_is_502_not_501():
    httpd = serve(RocmBackend(), "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        body = json.dumps(
            {
                "text": "Hello",
                "base_url": "http://127.0.0.1:1/v1",
                "model": "missing",
            }
        ).encode()
        req = Request(
            f"http://127.0.0.1:{httpd.server_address[1]}/v1/mind/turn",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            urlopen(req, timeout=5)
            raise AssertionError("unreachable mind should fail")
        except HTTPError as exc:
            assert exc.code == 502
            payload = json.loads(exc.read().decode())
            assert payload["amd_verified"] is False
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()
