# SPDX-License-Identifier: Apache-2.0
"""Subprocess worker run inside isolated LivePortrait venv (.venv-liveportrait)."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _prepare_driving_input(
    drv_path: Path,
    tmp_dir: Path,
    *,
    start_frame: int = 0,
    max_frames: int = 90,
) -> Path:
    """Slice overly long driving .mp4/.pkl cleanly and fill missing legacy .pkl keys."""
    if drv_path.suffix.lower() == ".pkl":
        with open(drv_path, "rb") as f:
            dct = pickle.load(f)
        if not isinstance(dct, dict):
            return drv_path
        motion = list(dct.get("motion") or [])
        s = min(start_frame, max(0, len(motion) - 10)) if motion else 0
        e = min(len(motion), s + max_frames) if (max_frames > 0 and motion) else len(motion)
        needs_slice = motion and (s > 0 or e < len(motion))
        needs_patch = (
            ("c_eyes_lst" not in dct and "c_d_eyes_lst" not in dct)
            or ("c_lip_lst" not in dct and "c_d_lip_lst" not in dct)
        )
        if not needs_slice and not needs_patch:
            return drv_path
        patched = dict(dct)
        if needs_slice:
            patched["motion"] = motion[s:e]
            patched["n_frames"] = len(patched["motion"])
            for k in ("c_eyes_lst", "c_d_eyes_lst", "c_lip_lst", "c_d_lip_lst"):
                if isinstance(patched.get(k), list):
                    patched[k] = patched[k][s:e]
        n_frames = int(patched.get("n_frames") or len(patched.get("motion") or []))
        if "c_eyes_lst" not in patched and "c_d_eyes_lst" not in patched:
            patched["c_d_eyes_lst"] = [np.array([[0.32]], dtype=np.float32) for _ in range(n_frames)]
        if "c_lip_lst" not in patched and "c_d_lip_lst" not in patched:
            patched["c_d_lip_lst"] = [np.array([[0.0]], dtype=np.float32) for _ in range(n_frames)]
        out = tmp_dir / f"compat_{drv_path.name}"
        with open(out, "wb") as f:
            pickle.dump(patched, f)
        return out

    # Trim long driving videos into tmp_dir before crop/landmark detection.
    cap = cv2.VideoCapture(str(drv_path))
    if not cap.isOpened():
        return drv_path
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()
    if max_frames <= 0 or (total > 0 and total <= max_frames and start_frame == 0):
        return drv_path
    out_mp4 = tmp_dir / f"slice_{drv_path.stem}.mp4"
    frames, src_fps = _read_video_rgb(drv_path)
    sub = frames[start_frame : start_frame + max_frames] if max_frames > 0 else frames[start_frame:]
    if not sub:
        sub = frames[:max_frames]
    _write_mp4_rgb(sub, out_mp4, fps=max(15, int(round(src_fps))))
    return out_mp4


def _fit_square_rgb(frame_rgb: np.ndarray, size: int) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    if h == size and w == size:
        return frame_rgb
    scale = max(size / max(1, w), size / max(1, h))
    nw = max(size, int(round(w * scale)))
    nh = max(size, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(frame_rgb, (nw, nh), interpolation=interp)
    x0 = max(0, (nw - size) // 2)
    y0 = max(0, (nh - size) // 2)
    return resized[y0 : y0 + size, x0 : x0 + size]


def _read_video_rgb(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open rendered video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames, (fps if fps > 1.0 else 25.0)


def _write_mp4_rgb(frames: list[np.ndarray], out_path: Path, fps: int = 25) -> None:
    import av

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    h, w = frames[0].shape[:2]
    container = av.open(str(tmp_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps)
    except Exception:
        stream = container.add_stream("mpeg4", rate=fps)
    ctx = getattr(stream, "cctx", stream)
    ctx.width = int(w)
    ctx.height = int(h)
    ctx.pix_fmt = "yuv420p"
    try:
        ctx.options = {"preset": "veryfast", "crf": "16"}
    except Exception:
        pass
    try:
        for fr in frames:
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr, dtype=np.uint8), format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()
    os.replace(tmp_path, out_path)


def _resample_to_fps_and_block(
    frames: list[np.ndarray],
    src_fps: float,
    target_fps: int = 25,
    block_frames: int = 10,
) -> list[np.ndarray]:
    if not frames:
        return []
    n_src = len(frames)
    dur_s = n_src / max(1.0, float(src_fps))
    n_tgt = max(block_frames, int(round(dur_s * target_fps)))
    # Snap strictly downward to an exact multiple of block_frames (>= block_frames).
    n_tgt = max(block_frames, (n_tgt // block_frames) * block_frames)
    if n_tgt == n_src:
        return frames
    idx = np.linspace(0, n_src - 1, n_tgt).round().astype(int)
    return [frames[int(i)] for i in idx]


def _smooth_neutral_bookend(frames: list[np.ndarray], source_rgb: np.ndarray, tail_blend: int = 6) -> list[np.ndarray]:
    """Blend tail frames smoothly forward back onto source neutral pose."""
    n = len(frames)
    if n <= 4 or tail_blend <= 0:
        return frames
    h, w = frames[0].shape[:2]
    home = _fit_square_rgb(source_rgb, w) if source_rgb.shape[:2] != (h, w) else source_rgb
    home_f = home.astype(np.float32)
    out = [f.copy() for f in frames]
    out[0] = home.copy()
    hb = min(2, n // 5)
    for i in range(1, hb + 1):
        t = i / float(hb + 1)
        alpha = t * t * (3.0 - 2.0 * t)
        blended = (1.0 - alpha) * home_f + alpha * out[i].astype(np.float32)
        out[i] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    tb = min(max(3, tail_blend), max(3, n // 3))
    start_tail = max(hb + 1, n - tb)
    span = max(1, n - 1 - start_tail)
    for idx in range(start_tail, n):
        t = (idx - start_tail) / float(span)
        alpha = t * t * (3.0 - 2.0 * t)
        blended = (1.0 - alpha) * out[idx].astype(np.float32) + alpha * home_f
        out[idx] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    out[-1] = home.copy()
    return out


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    lp_root = Path(job["liveportrait_root"]).resolve()
    if str(lp_root) not in sys.path:
        sys.path.insert(0, str(lp_root))
    os.chdir(str(lp_root))

    from src.config.argument_config import ArgumentConfig
    from src.config.crop_config import CropConfig
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_pipeline import LivePortraitPipeline

    src_path = Path(job["source"]).resolve()
    drv_path = Path(job["driving"]).resolve()
    out_master = Path(job["out_master"]).resolve()
    out_playback = Path(job["out_playback"]).resolve()
    out_template = Path(job["out_template"]).resolve() if job.get("out_template") else None

    force_cpu = bool(job.get("force_cpu", False))
    relative_motion = bool(job.get("relative_motion", True))
    multiplier = float(job.get("driving_multiplier", 1.0))
    animation_region = str(job.get("animation_region") or "all")
    tail_blend = int(job.get("tail_blend_frames", 6))
    max_frames = int(job.get("max_frames") or 90)
    start_frame = max(0, int(job.get("start_frame") or 0))

    with tempfile.TemporaryDirectory(prefix="lp-job-") as tmp_str:
        tmp_dir = Path(tmp_str)
        actual_drv = _prepare_driving_input(drv_path, tmp_dir, start_frame=start_frame, max_frames=max_frames)
        render_dir = tmp_dir / "render"
        render_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        used_cpu = force_cpu
        try:
            inf_cfg = InferenceConfig(
                flag_use_half_precision=(not force_cpu),
                flag_force_cpu=force_cpu,
                flag_pasteback=True,
                flag_relative_motion=relative_motion,
                flag_stitching=True,
                driving_multiplier=multiplier,
                animation_region=animation_region,  # type: ignore[arg-type]
                output_fps=25,
            )
            pipe = LivePortraitPipeline(inference_cfg=inf_cfg, crop_cfg=CropConfig())
            args = ArgumentConfig(
                source=str(src_path),
                driving=str(actual_drv),
                output_dir=str(render_dir),
                flag_use_half_precision=(not force_cpu),
                flag_force_cpu=force_cpu,
                flag_pasteback=True,
                flag_relative_motion=relative_motion,
                flag_stitching=True,
                driving_multiplier=multiplier,
                animation_region=animation_region,  # type: ignore[arg-type]
            )
            wfp, _wfp_concat = pipe.execute(args)
        except Exception:
            if force_cpu:
                raise
            used_cpu = True
            inf_cfg = InferenceConfig(
                flag_use_half_precision=False,
                flag_force_cpu=True,
                flag_pasteback=True,
                flag_relative_motion=relative_motion,
                flag_stitching=True,
                driving_multiplier=multiplier,
                animation_region=animation_region,  # type: ignore[arg-type]
                output_fps=25,
            )
            pipe = LivePortraitPipeline(inference_cfg=inf_cfg, crop_cfg=CropConfig())
            args = ArgumentConfig(
                source=str(src_path),
                driving=str(actual_drv),
                output_dir=str(render_dir),
                flag_use_half_precision=False,
                flag_force_cpu=True,
                flag_pasteback=True,
                flag_relative_motion=relative_motion,
                flag_stitching=True,
                driving_multiplier=multiplier,
                animation_region=animation_region,  # type: ignore[arg-type]
            )
            wfp, _wfp_concat = pipe.execute(args)

        if out_template is not None and drv_path.suffix.lower() != ".pkl":
            generated_pkl = drv_path.with_suffix(".pkl")
            if generated_pkl.is_file():
                out_template.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(generated_pkl, out_template)

        raw_frames, raw_fps = _read_video_rgb(Path(wfp))
        if not raw_frames:
            raise RuntimeError("LivePortrait produced 0 output frames")

        aligned_master = _resample_to_fps_and_block(raw_frames, raw_fps, target_fps=25, block_frames=10)
        src_bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB) if src_bgr is not None else aligned_master[0]

        mh, mw = aligned_master[0].shape[:2]
        src_master = src_rgb if src_rgb.shape[:2] == (mh, mw) else cv2.resize(src_rgb, (mw, mh), interpolation=cv2.INTER_LANCZOS4)
        master_final = _smooth_neutral_bookend(aligned_master, src_master, tail_blend=tail_blend)
        _write_mp4_rgb(master_final, out_master, fps=25)

        playback_raw = [_fit_square_rgb(fr, 512) for fr in master_final]
        _write_mp4_rgb(playback_raw, out_playback, fps=25)

        elapsed_s = round(time.perf_counter() - t0, 2)
        return {
            "ok": True,
            "frames": len(playback_raw),
            "fps": 25,
            "master_size": [mw, mh],
            "playback_size": [512, 512],
            "device": "cpu" if used_cpu else "rocm",
            "elapsed_s": elapsed_s,
            "out_master": str(out_master),
            "out_playback": str(out_playback),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    res = run_job(job)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
