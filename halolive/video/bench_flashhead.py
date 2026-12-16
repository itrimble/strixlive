# SPDX-License-Identifier: Apache-2.0
"""Time one FlashHead chunk. Unmeasured until this script prints a number on gfx1151.

Usage on the Strix box, after the weights download::

    export HALOLIVE_FLASHHEAD_SRC=$HOME/SoulX-FlashHead
    export FLASHHEAD_LOSSY_ACCEL=0
    python -m halolive.video.bench_flashhead --frames 24 --download

``FLASHHEAD_LOSSY_ACCEL`` stays 0. That switch is the upstream FP8/vLLM path
and is CUDA-oriented. Do not install ``flash_attn``. Attention has to fall
through to PyTorch SDPA; if the upstream code imports ``flash_attn`` and
raises, this script records the exception and does not invent a time.

The official pipeline's ``generate`` mixes diffusion and the VAE. When the
loaded pipeline has ``vae.decode``, that call is timed on its own and
diffusion is the remainder of ``generate``. If ``decode`` is never called,
``decode_s`` is null.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

from halolive.video.flashhead import FLASHHEAD_SPEC, download_checkpoint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time one FlashHead chunk on the current GPU")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--weights", default=os.environ.get("HALOLIVE_FLASHHEAD_WEIGHTS", "weights/flashhead"))
    parser.add_argument("--flashhead-src", default=os.environ.get("HALOLIVE_FLASHHEAD_SRC", ""))
    parser.add_argument("--image", default="")
    parser.add_argument("--audio", default="")
    args = parser.parse_args(argv)
    os.environ["FLASHHEAD_LOSSY_ACCEL"] = "0"

    report: dict[str, Any] = {
        "spec": FLASHHEAD_SPEC,
        "frames_requested": args.frames,
        "amd_verified": False,
        "lip_sync": False,
        "measured_on_amd": False,
        "diffusion_s": None,
        "decode_s": None,
        "wall_s": None,
        "frames_produced": None,
        "gate_960ms_for_24_frames": None,
    }
    try:
        import torch
    except ImportError as exc:
        report["error"] = f"torch is not installed: {exc}"
        _emit(report)
        return 2
    report["hip"] = getattr(torch.version, "hip", None)
    report["cuda_is_available"] = bool(torch.cuda.is_available())
    if not report["hip"] or not report["cuda_is_available"]:
        report["error"] = "This benchmark needs a HIP PyTorch and a visible GPU. It was not run."
        _emit(report)
        return 2

    if args.download:
        download_checkpoint(args.weights)
        report["downloaded"] = args.weights

    dit_path = os.path.join(args.weights, "SoulX-FlashHead-1_3B", "Model_Pro", "diffusion_pytorch_model.safetensors")
    if os.path.isfile(dit_path):
        from halolive.video.flashhead import load_dit_bf16

        started = time.perf_counter()
        loaded = load_dit_bf16(dit_path, device="cuda")
        torch.cuda.synchronize()
        report["weight_load_s"] = round(time.perf_counter() - started, 3)
        report["dit_params"] = loaded["params"]
        del loaded
        torch.cuda.empty_cache()

    if not args.flashhead_src:
        report["error"] = (
            "Weights may be on disk, but generation needs the SoulX-FlashHead source. "
            "Set HALOLIVE_FLASHHEAD_SRC to a clone of https://github.com/Soul-AILab/SoulX-FlashHead. "
            "No frame time was measured."
        )
        _emit(report)
        return 3
    if not args.image or not args.audio:
        report["error"] = "Pass --image and --audio for one chunk. No frame time was measured."
        _emit(report)
        return 3

    sys.path.insert(0, args.flashhead_src)
    try:
        chunk = _run_upstream_chunk(args.weights, args.image, args.audio, args.flashhead_src)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["note"] = "Generation failed. The 960 ms gate is unmeasured."
        _emit(report)
        return 4
    report.update(chunk)
    report["measured_on_amd"] = bool(report.get("hip"))
    report["amd_verified"] = False
    report["lip_sync"] = False
    _emit(report)
    return 0


def _run_upstream_chunk(weights: str, image: str, audio: str, src: str) -> dict[str, Any]:
    import torch

    os.chdir(src)
    from flash_head.inference import get_audio_embedding, get_base_data, get_pipeline

    ckpt = os.path.join(weights, "SoulX-FlashHead-1_3B")
    wav2vec = os.path.join(weights, "wav2vec2-base-960h")
    pipeline = get_pipeline(world_size=1, ckpt_dir=ckpt, model_type="pro", wav2vec_dir=wav2vec)
    get_base_data(pipeline, cond_image_path_or_dir=image, base_seed=0, use_face_crop=False)
    import numpy as np

    audio_array = _load_audio(audio)
    decode_s = {"value": 0.0, "calls": 0}
    vae = _find_vae(pipeline)
    if vae is not None and hasattr(vae, "decode"):
        original = vae.decode

        def timed_decode(*args: Any, **kwargs: Any) -> Any:
            torch.cuda.synchronize()
            started = time.perf_counter()
            out = original(*args, **kwargs)
            torch.cuda.synchronize()
            decode_s["value"] += time.perf_counter() - started
            decode_s["calls"] += 1
            return out

        vae.decode = timed_decode  # type: ignore[method-assign]

    embedding = get_audio_embedding(pipeline, audio_array)
    torch.cuda.synchronize()
    started = time.perf_counter()
    from flash_head.inference import run_pipeline

    frames = run_pipeline(pipeline, embedding)
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    produced = int(frames.shape[0]) if hasattr(frames, "shape") else None
    decode = decode_s["value"] if decode_s["calls"] else None
    diffusion = None if decode is None else max(0.0, wall - decode)
    gate = None
    if produced:
        scaled_24 = wall * 24.0 / produced
        gate = scaled_24 < 0.960
    return {
        "wall_s": round(wall, 4),
        "diffusion_s": None if diffusion is None else round(diffusion, 4),
        "decode_s": None if decode is None else round(decode, 4),
        "decode_calls": decode_s["calls"],
        "frames_produced": produced,
        "gate_960ms_for_24_frames": gate,
        "gate_note": (
            "gate_960ms_for_24_frames scales this chunk's wall time to 24 frames. "
            "It is a pass only when frames_produced is the chunk you care about. "
            "lip_sync stays false until a person watches the clip."
        ),
        "audio_samples": int(np.size(audio_array)),
    }


def _find_vae(pipeline: Any) -> Any:
    for name in ("vae", "video_vae", "autoencoder"):
        if hasattr(pipeline, name):
            return getattr(pipeline, name)
    return None


def _load_audio(path: str) -> Any:
    import numpy as np

    if path.endswith(".wav"):
        import wave

        with wave.open(path, "rb") as handle:
            raw = handle.readframes(handle.getnframes())
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if handle.getnchannels() > 1:
                samples = samples.reshape(-1, handle.getnchannels()).mean(axis=1)
            return samples
    raise RuntimeError("pass a 16-bit PCM wav; librosa is not required")


def _emit(report: dict[str, Any]) -> None:
    print(json.dumps(report, indent=2, default=str), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
