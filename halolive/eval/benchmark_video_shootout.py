# SPDX-License-Identifier: Apache-2.0
"""Reproducible ROCm video head-to-head shootout: AvatarForcing sweep vs MuseTalk v1.5."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_wav_16k(wav_path: str) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != 16000:
        from math import gcd

        g = gcd(int(sr), 16000)
        audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def benchmark_avatarforcing(
    *,
    portrait_path: str,
    pcm_16k: np.ndarray,
    out_dir: Path,
    configs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    import torch
    from halolive.video.avatarforcing import AvatarForcingRunner, pixels_to_rgb24

    rows: list[dict[str, Any]] = []
    block_samples = 10 * 640  # 10 frames @ 25 fps = 400 ms = 6400 samples @ 16 kHz
    n_bench_blocks = min(10, max(4, len(pcm_16k) // block_samples))

    for cfg in configs:
        tag = str(cfg["tag"])
        nfe = int(cfg["nfe"])
        flow_dtype = str(cfg["flow_dtype"])
        decoder_dtype = str(cfg.get("decoder_dtype", "fp16"))
        fast_decoder = bool(cfg.get("fast_decoder", True))
        compile_flow = cfg.get("compile_flow")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_init0 = time.perf_counter()
        runner = AvatarForcingRunner(
            nfe=nfe,
            flow_dtype=flow_dtype,
            decoder_dtype=decoder_dtype,
            fast_decoder=fast_decoder,
            compile_flow=compile_flow,
            a_cfg_scale=2.0,
            closure_boost=0.65,
        )
        t_prime0 = time.perf_counter()
        runner.set_reference(portrait_path)
        t_prep_ms = (time.perf_counter() - t_init0) * 1000.0
        t_prime_ms = (time.perf_counter() - t_prime0) * 1000.0

        # Warmup 3 blocks (triggers dynamo compile if enabled)
        for bi in range(3):
            sl = pcm_16k[bi * block_samples : (bi + 1) * block_samples]
            wa = runner.encode_audio_16k(sl)
            runner.step_block(wa, block_idx=bi, sync_timing=True)

        flow_ms_l, decode_ms_l, total_ms_l, fps_l = [], [], [], []
        saved_frames: list[np.ndarray] = []
        torch.cuda.reset_peak_memory_stats()
        for bi in range(n_bench_blocks):
            sl = pcm_16k[bi * block_samples : (bi + 1) * block_samples]
            t_enc0 = time.perf_counter()
            wa = runner.encode_audio_16k(sl)
            enc_ms = (time.perf_counter() - t_enc0) * 1000.0
            px, stats = runner.step_block(wa, block_idx=bi, sync_timing=True)
            flow_ms_l.append(stats.flow_s * 1000.0 + enc_ms)
            decode_ms_l.append(stats.decode_s * 1000.0)
            total_ms = stats.total_s * 1000.0 + enc_ms
            total_ms_l.append(total_ms)
            fps_l.append(10.0 / (total_ms / 1000.0))
            if bi in (1, 3, 5):
                rgb = px if isinstance(px, np.ndarray) else pixels_to_rgb24(px)
                saved_frames.append(rgb[min(4, len(rgb) - 1)])

        peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        if saved_frames:
            strip = np.concatenate(saved_frames, axis=1)
            cv2.imwrite(str(out_dir / f"af_{tag}_strip.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))

        row = {
            "model": "avatarforcing",
            "tag": tag,
            "nfe": nfe,
            "flow_dtype": flow_dtype,
            "decoder_dtype": decoder_dtype,
            "fast_decoder": fast_decoder,
            "compile_flow": compile_flow,
            "init_plus_prime_ms": round(t_prep_ms, 1),
            "prime_ms": round(t_prime_ms, 1),
            "chunk_flow_median_ms": round(statistics.median(flow_ms_l), 1),
            "chunk_decode_median_ms": round(statistics.median(decode_ms_l), 1),
            "chunk_total_median_ms": round(statistics.median(total_ms_l), 1),
            "fps_median": round(statistics.median(fps_l), 2),
            "ms_per_frame": round(statistics.median(total_ms_l) / 10.0, 2),
            "peak_alloc_gb": round(peak_gb, 3),
        }
        rows.append(row)
        print("AF:", json.dumps(row), flush=True)
        del runner
        torch.cuda.empty_cache()

    return rows


def benchmark_musetalk_v15(
    *,
    musetalk_dir: Path,
    portrait_path: str,
    pcm_16k: np.ndarray,
    out_dir: Path,
    batch_size: int = 8,
) -> dict[str, Any]:
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    if str(musetalk_dir) not in sys.path:
        sys.path.insert(0, str(musetalk_dir))

    from musetalk.models.unet import PositionalEncoding, UNet
    from musetalk.models.vae import VAE

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda:0")

    t_init0 = time.perf_counter()
    vae = VAE(model_path=str(musetalk_dir / "models" / "sd-vae"), resized_img=256, use_float16=True)
    unet = UNet(
        unet_config=str(musetalk_dir / "models" / "musetalkV15" / "musetalk.json"),
        model_path=str(musetalk_dir / "models" / "musetalkV15" / "unet.pth"),
        use_float16=True,
        device=device,
    )
    pe = PositionalEncoding(d_model=384).to(device=device, dtype=torch.float16)

    whisper_dir = str(musetalk_dir / "models" / "whisper")
    feat_ext = WhisperFeatureExtractor.from_pretrained(whisper_dir)
    whisper_enc = WhisperModel.from_pretrained(whisper_dir, dtype=torch.float16).encoder.to(device)
    whisper_enc.eval()
    t_init_ms = (time.perf_counter() - t_init0) * 1000.0

    # Prepare 256x256 lower-face / centered portrait crop matching 512x512 input
    orig_bgr = cv2.imread(portrait_path)
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    h, w = orig_rgb.shape[:2]
    # Use upper/center face bbox for realistic mouth-area latent inpainting test
    y1, y2 = int(h * 0.14), int(h * 0.86)
    x1, x2 = int(w * 0.14), int(w * 0.86)
    face_rgb = cv2.resize(orig_rgb[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
    face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)

    t_prep0 = time.perf_counter()
    ref_latent = vae.get_latents_for_unet(face_bgr).to(device=device, dtype=torch.float16)  # [1, 8, 32, 32]

    # Audio encoding matching MuseTalk Audio2Feature 50Hz x 5 hidden layers -> [50, 384] per video frame
    inputs = feat_ext(pcm_16k, sampling_rate=16000, return_tensors="pt")
    mel = inputs.input_features.to(device=device, dtype=torch.float16)
    n_frames = min(100, int((len(pcm_16k) / 16000.0) * 25.0))
    with torch.inference_mode():
        enc_out = whisper_enc(mel, output_hidden_states=True)
        # 5 encoder hidden states (embed + 4 layers) -> [1500, 5, 384]
        hs = torch.stack(list(enc_out.hidden_states[:5]), dim=2).squeeze(0)  # [1500, 5, 384]

    audio_chunks = []
    max_t = hs.shape[0]
    for vid_idx in range(n_frames):
        center = int(vid_idx * 50.0 / 25.0)
        left = center - 4
        right = center + 6
        idxs = [max(0, min(max_t - 1, k)) for k in range(left, right)]
        sel = hs[idxs].reshape(50, 384)
        audio_chunks.append(sel)
    audio_seq = torch.stack(audio_chunks, dim=0)  # [N, 50, 384]
    t_prep_ms = (time.perf_counter() - t_prep0) * 1000.0

    timesteps = torch.tensor([0], device=device)

    # Warmup 2 batches
    with torch.inference_mode():
        for _ in range(2):
            a_b = pe(audio_seq[:batch_size])
            l_b = ref_latent.repeat(a_b.shape[0], 1, 1, 1)
            pred = unet.model(l_b, timesteps, encoder_hidden_states=a_b).sample
            _ = vae.decode_latents(pred.to(dtype=vae.vae.dtype))
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    batch_times_ms = []
    out_frames: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, n_frames, batch_size):
            a_b = audio_seq[start : start + batch_size]
            bs = a_b.shape[0]
            l_b = ref_latent.repeat(bs, 1, 1, 1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            a_enc = pe(a_b)
            pred = unet.model(l_b, timesteps, encoder_hidden_states=a_enc).sample
            recon_bgr = vae.decode_latents(pred.to(dtype=vae.vae.dtype))
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if bs == batch_size:
                batch_times_ms.append(dt_ms)
            for f_bgr in recon_bgr:
                canvas = orig_bgr.copy()
                pasted = cv2.resize(f_bgr, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
                canvas[y1:y2, x1:x2] = pasted
                out_frames.append(canvas)

    peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    med_batch_ms = statistics.median(batch_times_ms)
    ms_per_frame = med_batch_ms / float(batch_size)
    fps = 1000.0 / max(ms_per_frame, 1e-6)

    sample_idxs = [min(len(out_frames) - 1, idx) for idx in (14, 34, 54)]
    strip_bgr = np.concatenate([out_frames[i] for i in sample_idxs], axis=1)
    cv2.imwrite(str(out_dir / "musetalk_v15_strip.png"), strip_bgr)

    row = {
        "model": "musetalk_v15",
        "tag": f"fp16_bs{batch_size}",
        "init_ms": round(t_init_ms, 1),
        "prep_portrait_plus_audio_ms": round(t_prep_ms, 1),
        "batch_size": batch_size,
        "batch_median_ms": round(med_batch_ms, 1),
        "ms_per_frame": round(ms_per_frame, 2),
        "fps_median": round(fps, 2),
        "peak_alloc_gb": round(peak_gb, 3),
        "frames_rendered": len(out_frames),
    }
    print("MT15:", json.dumps(row), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--portrait", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--musetalk-dir", default="/home/ian/models/media/MuseTalk")
    ap.add_argument("--out", default="/tmp/video_shootout")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pcm_16k = _load_wav_16k(args.wav)

    af_configs = [
        {"tag": "nfe12_fp32_fast", "nfe": 12, "flow_dtype": "fp32", "decoder_dtype": "fp16", "fast_decoder": True},
        {"tag": "nfe8_fp32_fast", "nfe": 8, "flow_dtype": "fp32", "decoder_dtype": "fp16", "fast_decoder": True},
        {"tag": "nfe6_fp32_fast", "nfe": 6, "flow_dtype": "fp32", "decoder_dtype": "fp16", "fast_decoder": True},
        {"tag": "nfe12_bf16_fast", "nfe": 12, "flow_dtype": "bf16", "decoder_dtype": "fp16", "fast_decoder": True},
        {"tag": "nfe8_bf16_fast", "nfe": 8, "flow_dtype": "bf16", "decoder_dtype": "fp16", "fast_decoder": True},
        {"tag": "nfe10_bf16_fast", "nfe": 10, "flow_dtype": "bf16", "decoder_dtype": "fp16", "fast_decoder": True},
    ]

    af_rows = benchmark_avatarforcing(
        portrait_path=args.portrait,
        pcm_16k=pcm_16k,
        out_dir=out_dir,
        configs=af_configs,
    )
    mt_bs8 = benchmark_musetalk_v15(
        musetalk_dir=Path(args.musetalk_dir),
        portrait_path=args.portrait,
        pcm_16k=pcm_16k,
        out_dir=out_dir,
        batch_size=8,
    )
    mt_bs1 = benchmark_musetalk_v15(
        musetalk_dir=Path(args.musetalk_dir),
        portrait_path=args.portrait,
        pcm_16k=pcm_16k,
        out_dir=out_dir,
        batch_size=1,
    )
    report = {"avatarforcing": af_rows, "musetalk_v15": [mt_bs8, mt_bs1]}
    (out_dir / "video_shootout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("VIDEO_SHOOTOUT_DONE")


if __name__ == "__main__":
    main()
