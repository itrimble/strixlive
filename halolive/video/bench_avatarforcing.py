# SPDX-License-Identifier: Apache-2.0
"""Benchmark AvatarForcing 10-frame (400 ms @ 25 fps) streaming blocks on gfx1151."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from halolive.video.avatarforcing import (
    AVATARFORCING_REPO,
    AVATARFORCING_WEIGHTS_MIRROR,
    WAV2VEC_REPO,
    AvatarForcingRunner,
    default_src_dir,
    default_weights_dir,
)


def download_weights(dest: str) -> str:
    """Download AvatarForcing checkpoints + wav2vec2 into ``dest``."""
    from huggingface_hub import snapshot_download

    os.makedirs(dest, exist_ok=True)
    snapshot_download(
        AVATARFORCING_WEIGHTS_MIRROR,
        local_dir=dest,
        allow_patterns=["flow_transformer.pth", "motion_autoencoder.pth"],
    )
    w2v_dir = os.path.join(dest, "wav2vec2-base-960h")
    if not os.path.exists(w2v_dir):
        snapshot_download(
            WAV2VEC_REPO,
            local_dir=w2v_dir,
            allow_patterns=[
                "model.safetensors",
                "config.json",
                "preprocessor_config.json",
                "feature_extractor_config.json",
                "vocab.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
        )
    return dest


def _load_wav_16k(path: str) -> np.ndarray:
    import librosa

    speech, _sr = librosa.load(path, sr=16000, mono=True)
    return np.asarray(speech, dtype=np.float32)


def _save_mp4_and_pngs(
    frames: list[np.ndarray],
    audio_path: str,
    out_dir: str,
    tag: str,
    fps: int = 25,
) -> tuple[str, str]:
    import imageio.v2 as imageio
    import imageio_ffmpeg

    os.makedirs(out_dir, exist_ok=True)
    allf = np.concatenate(frames, axis=0)
    mid_png = os.path.join(out_dir, f"{tag}_avatarforcing_mid.png")
    first_png = os.path.join(out_dir, f"{tag}_avatarforcing_first.png")
    imageio.imwrite(mid_png, allf[len(allf) // 2])
    imageio.imwrite(first_png, allf[min(5, len(allf) - 1)])

    tmp_mp4 = os.path.join(out_dir, f".tmp_{tag}_af.mp4")
    final_mp4 = os.path.join(out_dir, f"{tag}_avatarforcing_kokoro.mp4")
    with imageio.get_writer(
        tmp_mp4,
        format="mp4",
        mode="I",
        fps=fps,
        codec="h264",
        ffmpeg_params=["-bf", "0", "-pix_fmt", "yuv420p"],
    ) as writer:
        for frame in allf:
            writer.append_data(frame)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            tmp_mp4,
            "-i",
            audio_path,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            final_mp4,
        ],
        check=True,
        capture_output=True,
    )
    os.remove(tmp_mp4)
    return final_mp4, mid_png


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if args.download:
        download_weights(args.weights)

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false; run on GPU")

    t_load0 = time.perf_counter()
    runner = AvatarForcingRunner(
        src_dir=args.src,
        weights_dir=args.weights,
        device="cuda:0",
        nfe=args.nfe,
        a_cfg_scale=args.a_cfg,
        flow_dtype=args.flow_dtype,
        decoder_dtype=args.decoder_dtype,
        fast_decoder=not args.no_fast_decoder,
        compile_flow=args.compile_flow or None,
        compile_decoder=args.compile_decoder or None,
        seed=args.seed,
    )
    runner.set_reference(args.image)
    torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t_load0, 3)

    pcm_16k = _load_wav_16k(args.audio)
    t_w2v0 = time.perf_counter()
    feats = runner.encode_audio_16k(pcm_16k)
    torch.cuda.synchronize()
    w2v_s = round(time.perf_counter() - t_w2v0, 4)

    # Pad to multiple of block_frames (10) with pink-noise features
    rem = feats.shape[1] % runner.block_frames
    if rem:
        pad_n = runner.block_frames - rem
        tail, _ = runner.silence_slice(0, pad_n)
        feats = torch.cat([feats, tail], dim=1)

    n_blocks = feats.shape[1] // runner.block_frames
    all_rows: list[dict[str, Any]] = []
    last_frames: list[np.ndarray] = []

    for p in range(args.passes):
        torch.cuda.synchronize()
        t_p0 = time.perf_counter()
        runner.prime(decode=False)
        torch.cuda.synchronize()
        prime_s = round(time.perf_counter() - t_p0, 4)

        pass_frames: list[np.ndarray] = []
        for b in range(n_blocks):
            wa_blk = feats[:, b * runner.block_frames : (b + 1) * runner.block_frames, :]
            rgb_u8, st = runner.step_block(wa_blk, block_idx=b, sync_timing=True)
            row = {"pass_": p, "prime_s": prime_s if b == 0 else None, **asdict(st)}
            all_rows.append(row)
            print("BLOCK", json.dumps(row), flush=True)
            pass_frames.append(rgb_u8)
        last_frames = pass_frames

    steady = [r for r in all_rows if r["pass_"] == args.passes - 1 and r["block_idx"] >= 1]
    if not steady:
        steady = all_rows
    med_total = float(np.median([r["total_s"] for r in steady]))
    med_flow = float(np.median([r["flow_s"] for r in steady]))
    med_kv = float(np.median([r["kv_s"] for r in steady]))
    med_dec = float(np.median([r["decode_s"] for r in steady]))

    final_mp4, mid_png = _save_mp4_and_pngs(
        last_frames, args.audio, args.out_dir, args.tag, fps=runner.fps
    )

    out_json = os.path.join(args.out_dir, f"avatarforcing_chunks_{args.tag}.json")
    Path(out_json).write_text(json.dumps(all_rows, indent=1))

    summary = {
        "repo": AVATARFORCING_REPO,
        "device": torch.cuda.get_device_name(0),
        "hip": getattr(torch.version, "hip", None),
        "nfe": args.nfe,
        "flow_dtype": args.flow_dtype,
        "decoder_dtype": args.decoder_dtype,
        "fast_decoder": not args.no_fast_decoder,
        "compile_flow": args.compile_flow or None,
        "compile_decoder": args.compile_decoder or None,
        "load_s": load_s,
        "wav2vec_s": w2v_s,
        "steady_median_total_s": round(med_total, 4),
        "steady_median_flow_s": round(med_flow, 4),
        "steady_median_kv_s": round(med_kv, 4),
        "steady_median_decode_s": round(med_dec, 4),
        "steady_fps": round(runner.block_frames / med_total, 2) if med_total > 0 else 0.0,
        "gate_400ms_pass": med_total < 0.400,
        "peak_alloc_gb": max(r["peak_alloc_gb"] for r in all_rows),
        "json": out_json,
        "mp4": final_mp4,
        "mid_png": mid_png,
        "amd_verified": False,
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark AvatarForcing on Strix Halo")
    parser.add_argument("--src", default=default_src_dir())
    parser.add_argument("--weights", default=default_weights_dir())
    parser.add_argument("--image", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out-dir", default=os.path.expanduser("~/halolive-0.2/media"))
    parser.add_argument("--tag", default="af")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--nfe", type=int, default=10)
    parser.add_argument("--a-cfg", type=float, default=2.0)
    parser.add_argument("--flow-dtype", default="fp32", choices=("fp32", "bf16"))
    parser.add_argument("--decoder-dtype", default="fp16", choices=("fp16", "fp32"))
    parser.add_argument("--no-fast-decoder", action="store_true")
    parser.add_argument("--compile-flow", default="")
    parser.add_argument("--compile-decoder", default="")
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(run_benchmark(args), indent=2))


if __name__ == "__main__":
    main()
