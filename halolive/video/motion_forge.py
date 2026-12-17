# SPDX-License-Identifier: Apache-2.0
"""Local LTX-Video Image-to-Video Motion Forge engine for StrixLive on ROCm."""

from __future__ import annotations

import base64
import gc
import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

MOTION_FPS = 25
MOTION_SIZE = 512

_STD_IDLES = {
    "idle-warm",
    "idle-warm-b",
    "idle-warm-c",
    "idle-warm-d",
    "idle-breath",
    "idle-shrug",
    "idle-fidget",
    "idle-curious",
    "idle-think",
    "idle-smug",
    "idle-smile",
    "idle-amped",
}

STANDARD_CLIP_PROMPTS: dict[str, str] = {
    "idle-warm": "Calm attentive person listening with lips softly closed, gentle shoulder breath, soft blink and slight warm head poise, returning steadily to center, static camera and lighting.",
    "idle-warm-b": "Relaxed upright person looking steadily at the camera, lips softly closed, gentle natural breath, subtle nod and natural blink settling back calmly, static framing.",
    "idle-warm-c": "Composed attentive expression with mouth gently closed, soft natural blinks and subtle relaxed head shift settling back upright, static camera and lighting.",
    "idle-warm-d": "Calm settled listening pose, lips softly closed, gentle breath and a soft blink, returning smoothly to center, static camera and lighting.",
    "idle-breath": "Person looks calmly at camera with lips gently closed, slow steady breath lifting shoulders and exhaling smoothly back to rest with a soft blink, static framing.",
    "idle-shrug": "Attentive person with mouth relaxed closed makes a slight easy shoulder movement and warm head poise, settling calmly back upright, static framing.",
    "idle-fidget": "Subtle natural posture shift and brief blink with lips relaxed closed, returning smoothly to steady eye contact, static camera and lighting.",
    "idle-curious": "Person tilts head gently with warm curiosity, eyebrows lifting slightly, lips relaxed closed, then levels head smoothly back upright, static framing.",
    "idle-think": "Person glances slightly upward thoughtfully with lips gently closed, pauses briefly, then returns eyes smoothly to camera with a soft blink, static framing.",
    "idle-smug": "Person gives a subtle amused closed-mouth half-smile with warm eye crinkles, then relaxes calmly back to neutral gaze, static framing.",
    "idle-smile": "Gentle warm closed-mouth smile blooming softly with relaxed eye crinkles, then easing calmly back to rest, static camera and lighting.",
    "idle-amped": "Bright engaged expression with lifted brows and warm closed-mouth smile, slight eager nod forward then settling calmly back upright, static framing.",
    "smile": "Person breaks into a genuine warm smile with relaxed eyes and soft eye crinkles, then gradually relaxes back into a calm closed-mouth resting gaze, static camera and lighting.",
    "laugh": "Person gives a light genuine chuckle with a warm joyful smile and gentle shoulder movement, then settles calmly back to resting poise, static framing.",
    "nod": "Person gives one clear friendly slow nod of agreement with lips softly closed while keeping warm eye contact, then settles steadily upright, static camera and lighting.",
    "head-shake": "Person gives a gentle polite slow side-to-side head shake with open attentive eyes and relaxed closed lips, returning steadily center, static camera and lighting.",
    "wave": "Person raises one hand gently near shoulder height for a brief friendly wave with a warm smile, then lowers the hand back down cleanly, static framing.",
    "thumbs-up": "Person raises a clear friendly thumbs-up gesture near chest height with a warm smile, then lowers hand calmly back out of frame, static lighting.",
    "peace": "Person raises a relaxed two-finger V peace sign cleanly with a warm expression, then lowers hand steadily back down to rest, static framing.",
    "shrug": "Good-natured casual shrug lifting both shoulders slightly with raised brows and relaxed closed smile, settling shoulders calmly back down, static framing.",
    "wink": "Person gives a quick lighthearted single-eye wink with a slight playful grin while keeping the other eye open, then relaxes cleanly back to center, static framing.",
    "eye-roll": "Good-humored light upward glance with open eyes and a tiny amused smirk, then returning steadily back to camera gaze, static framing.",
    "std_smile": "Person breaks into a genuine warm smile with relaxed eyes and soft eye crinkles, then gradually relaxes back into a calm closed-mouth resting gaze, static camera and lighting.",
    "std_laugh": "Person gives a light genuine chuckle with a warm joyful smile and gentle shoulder movement, then settles calmly back to resting poise, static framing.",
    "std_nod": "Person gives one clear friendly slow nod of agreement with lips softly closed while keeping warm eye contact, then settles steadily upright, static camera and lighting.",
    "std_head_shake": "Person gives a gentle polite slow side-to-side head shake with open attentive eyes and relaxed closed lips, returning steadily center, static camera and lighting.",
    "std_wave": "Person raises one hand gently near shoulder height for a brief friendly wave with a warm smile, then lowers the hand back down cleanly, static framing.",
    "std_thumbs_up": "Person raises a clear friendly thumbs-up gesture near chest height with a warm smile, then lowers hand calmly back out of frame, static lighting.",
    "std_peace": "Person raises a relaxed two-finger V peace sign cleanly with a warm expression, then lowers hand steadily back down to rest, static framing.",
    "std_shrug": "Good-natured casual shrug lifting both shoulders slightly with raised brows and relaxed closed smile, settling shoulders calmly back down, static framing.",
    "std_wink": "Person gives a quick lighthearted single-eye wink with a slight playful grin while keeping the other eye open, then relaxes cleanly back to center, static framing.",
    "std_eye_roll": "Good-humored light upward glance with open eyes and a tiny amused smirk, then returning steadily back to camera gaze, static framing.",
    "std_return_home": "The person naturally relaxes and settles back into their calm resting pose looking at the camera, static framing.",
    # Alias keys used by direct CLI/unit calls
    "warm_presence": "Calm attentive person listening quietly with mouth relaxed closed, subtle breathing and natural blinks, static camera and lighting.",
    "easy_presence": "Relaxed upright person looking steadily at the camera, lips softly closed, gentle natural breathing and a soft blink, static framing.",
    "calm_presence": "Composed attentive expression with mouth gently closed, soft natural micro-blinks and tiny head poise, static camera and lighting.",
    "settled_presence": "Calm settled listening pose, mouth closed, gentle breathing and a faint natural blink, static camera and lighting.",
    "deep_breath": "Person looks steadily at camera with lips gently closed, slow calm inhale lifting shoulders slightly and soft blink, static framing.",
    "easy_shrug": "Attentive person with mouth relaxed closed makes a gentle shoulder shift and slight head poise, soft blink, static framing.",
    "natural_shift": "Subtle natural posture shift, brief attentive glance and blink with mouth relaxed closed, static camera and lighting.",
    "curious_idle": "Person tilts head slightly with warm curiosity, eyebrows rising gently, mouth relaxed closed, eyes bright on camera, static framing.",
    "thoughtful_idle": "Person glances slightly upward for a brief thoughtful moment with lips gently pressed closed and slow blink, static camera and lighting.",
    "playful_idle": "Person gives a subtle amused closed-mouth half-smile with warm crinkles around the eyes and gentle head poise, static framing.",
    "smiling_idle": "Warm closed-mouth gentle smile with soft eye crinkles and natural blink, static camera and lighting.",
    "excited_idle": "Bright engaged expression with lifted brows and warm smile, subtle eager poise forward, static camera and lighting.",
    "warm_smile": "Genuine warm smile blooming smoothly with relaxed eye crinkles and steady head framing, static camera and lighting.",
    "natural_laugh": "Light natural joyful chuckle with genuine warm smile and soft shoulder bounce, static camera and lighting.",
    "listening_nod": "Person gives a gentle friendly closed-mouth nod of agreement while maintaining warm eye contact, static camera and lighting.",
    "gentle_head_shake": "Gentle polite closed-mouth side-to-side head shake with calm attentive eyes, static camera and lighting.",
    "friendly_wave": "Person raises one hand near shoulder level for a warm natural friendly wave while smiling softly at the camera, static framing.",
    "thumbs_up": "Person raises a clear friendly thumbs-up gesture near chest height with a warm smile, static camera and lighting.",
    "peace_sign": "Person raises a relaxed two-finger V peace sign cleanly with a warm expression, static camera and lighting.",
    "casual_shrug": "Good-natured casual shrug lifting both shoulders slightly with raised brows and closed-mouth smile, static framing.",
    "playful_wink": "Quick charming friendly wink with one eye and a slight relaxed closed-mouth grin, static camera and lighting.",
    "amused_eye_roll": "Lighthearted good-humored brief upward glance with a tiny amused closed-mouth smirk, static framing.",
}


def motion_model_dir() -> Path:
    raw = os.environ.get("HALOLIVE_MOTION_MODEL_DIR", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path(__file__).resolve().parents[2] / "weights" / "ltx-video"


def motion_clips_root() -> Path:
    raw = os.environ.get("HALOLIVE_MOTION_CLIPS_DIR", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path.home() / ".config" / "halolive" / "motion_clips"


def sparklive_avatars_dir() -> Path:
    raw = os.environ.get("SPARKLIVE_ASSETS_DIR", "").strip()
    base = Path(os.path.expanduser(raw)) if raw else (Path.home() / ".cache" / "halolive-sparklive")
    return base / "avatars"


def motion_forge_available() -> bool:
    if os.environ.get("HALOLIVE_MOTION_FORGE", "1").strip() == "0":
        return False
    root = motion_model_dir()
    return (root / "model_index.json").is_file() or (
        root / "ltxv-2b-0.9.8-distilled.safetensors"
    ).is_file()


def _sanitize_slug(raw: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip().lower()).strip("_")
    return clean or "default"


def _snap_ltx_frames(num_frames: int) -> int:
    n = max(17, min(73, int(num_frames)))
    k = max(2, round((n - 1) / 8.0))
    return 8 * k + 1


def load_portrait_rgb24(image_path: str | Path, size: int = MOTION_SIZE) -> np.ndarray:
    with Image.open(image_path) as img:
        fitted = ImageOps.fit(img.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS)
        return np.asarray(fitted, dtype=np.uint8).copy()


def match_portrait_tone(frames_u8: np.ndarray, ref_u8: np.ndarray) -> np.ndarray:
    """Match per-channel mean and std of generated frames to the portrait reference."""
    if frames_u8.size == 0:
        return frames_u8
    ref_f = ref_u8.astype(np.float32)
    ref_mean = ref_f.mean(axis=(0, 1), keepdims=True)
    ref_std = np.maximum(ref_f.std(axis=(0, 1), keepdims=True), 4.0)

    out = frames_u8.astype(np.float32)
    cur_mean = out.mean(axis=(1, 2), keepdims=True)
    cur_std = np.maximum(out.std(axis=(1, 2), keepdims=True), 4.0)
    matched = (out - cur_mean) * (ref_std / cur_std) + ref_mean
    # Keep tone correction gentle so highlights and beard detail do not clip.
    blended = 0.75 * matched + 0.25 * out
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def bookend_frames_to_home(
    frames_u8: np.ndarray,
    ref_u8: np.ndarray,
    *,
    head_blend_frames: int = 2,
    tail_blend_frames: int = 12,
) -> np.ndarray:
    """Smoothly bookend clip start and end back onto the resting portrait frame."""
    n = int(frames_u8.shape[0])
    if n <= 1:
        return frames_u8.copy()
    out = frames_u8.astype(np.float32).copy()
    home = ref_u8.astype(np.float32)

    out[0] = home
    hb = min(max(0, int(head_blend_frames)), n // 3)
    for i in range(1, hb + 1):
        t = i / float(hb + 1)
        alpha = t * t * (3.0 - 2.0 * t)
        out[i] = (1.0 - alpha) * home + alpha * out[i]

    tb = min(max(4, int(tail_blend_frames)), max(4, n // 2))
    start_tail = max(hb + 1, n - tb)
    span = max(1, n - 1 - start_tail)
    for idx in range(start_tail, n):
        t = (idx - start_tail) / float(span)
        alpha = t * t * (3.0 - 2.0 * t)
        out[idx] = (1.0 - alpha) * out[idx] + alpha * home
    out[-1] = home
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def boomerang_return_to_home(
    frames_u8: np.ndarray,
    ref_u8: np.ndarray,
    *,
    target_frames: int = 49,
    head_blend_frames: int = 2,
) -> np.ndarray:
    """Return a crisp forward clip smoothly along its own frames back onto home without double-exposure ghosting."""
    n_src = int(frames_u8.shape[0])
    if n_src <= 1:
        return frames_u8.copy()
    home = ref_u8.astype(np.float32)
    fwd = frames_u8.astype(np.float32).copy()
    fwd[0] = home
    hb = min(max(0, int(head_blend_frames)), n_src // 4)
    for i in range(1, hb + 1):
        t = i / float(hb + 1)
        alpha = t * t * (3.0 - 2.0 * t)
        fwd[i] = (1.0 - alpha) * home + alpha * fwd[i]

    n_target = max(n_src + 4, int(target_frames))
    ret_len = n_target - n_src
    ret_frames = np.empty((ret_len, fwd.shape[1], fwd.shape[2], 3), dtype=np.float32)
    max_idx = float(n_src - 1)
    for j in range(ret_len):
        t = (j + 1) / float(ret_len)
        u = 0.5 * (1.0 - math.cos(math.pi * t))
        pos = max(0.0, min(max_idx, max_idx * (1.0 - u)))
        lo = int(math.floor(pos))
        hi = min(n_src - 1, lo + 1)
        frac = pos - lo
        ret_frames[j] = (1.0 - frac) * fwd[lo] + frac * fwd[hi]
    ret_frames[-1] = home
    combined = np.concatenate([fwd, ret_frames], axis=0)
    return np.clip(np.rint(combined), 0, 255).astype(np.uint8)


def forward_settle_to_home(
    frames_u8: np.ndarray,
    ref_u8: np.ndarray,
    *,
    head_blend_frames: int = 4,
    tail_blend_frames: int = 8,
) -> np.ndarray:
    """Keep all motion strictly forward-only, gently easing first/last frames onto the home portrait."""
    return bookend_frames_to_home(
        frames_u8,
        ref_u8,
        head_blend_frames=head_blend_frames,
        tail_blend_frames=tail_blend_frames,
    )


def write_mp4_rgb24(frames_u8: np.ndarray, out_path: Path, *, fps: int = MOTION_FPS) -> None:
    import av

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    codec = "libx264"
    try:
        container = av.open(str(tmp_path), mode="w")
        stream = container.add_stream(codec, rate=fps)
    except Exception:
        container = av.open(str(tmp_path), mode="w")
        stream = container.add_stream("mpeg4", rate=fps)
    ctx = getattr(stream, "cctx", stream)
    ctx.width = int(frames_u8.shape[2])
    ctx.height = int(frames_u8.shape[1])
    ctx.pix_fmt = "yuv420p"
    try:
        ctx.options = {"preset": "veryfast", "crf": "18"}
    except Exception:
        pass
    try:
        for i in range(frames_u8.shape[0]):
            vframe = av.VideoFrame.from_ndarray(frames_u8[i], format="rgb24")
            for pkt in stream.encode(vframe):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()
    os.replace(tmp_path, out_path)


def read_mp4_rgb24(mp4_path: Path, *, size: int = MOTION_SIZE) -> list[bytes]:
    import av

    frames: list[bytes] = []
    with av.open(str(mp4_path)) as container:
        for vframe in container.decode(video=0):
            if vframe.width != size or vframe.height != size:
                rgb_img = ImageOps.fit(
                    vframe.to_image().convert("RGB"),
                    (size, size),
                    method=Image.Resampling.LANCZOS,
                )
                arr = np.asarray(rgb_img, dtype=np.uint8)
            else:
                arr = vframe.to_ndarray(format="rgb24")
            frames.append(np.ascontiguousarray(arr).tobytes())
    return frames


class MotionForgeEngine:
    """Thread-safe local LTX-Video I2V clip generator and catalog manager."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipe: Any = None
        self._pipe_mode: str | None = None
        self._prompts: dict[str, str] = dict(STANDARD_CLIP_PROMPTS)
        self._unload_timer: threading.Timer | None = None
        self._last_used_at: float = 0.0
        self._active_forges: int = 0

    def unload_now(self) -> None:
        """Immediately offload LTX-Video weights from GPU back to CPU RAM."""
        import torch

        with self._lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
            if self._pipe is not None:
                self._pipe.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

    def _schedule_idle_unload_unlocked(self, delay_s: float) -> None:
        if self._unload_timer is not None:
            self._unload_timer.cancel()
            self._unload_timer = None
        if delay_s <= 0.0:
            return

        def _fire() -> None:
            import torch

            with self._lock:
                self._unload_timer = None
                if self._active_forges > 0 or self._pipe is None:
                    return
                if (time.monotonic() - self._last_used_at) < max(0.5, delay_s - 0.5):
                    return
                self._pipe.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

        timer = threading.Timer(delay_s, _fire)
        timer.daemon = True
        timer.start()
        self._unload_timer = timer

    def encode_prompt(self, prompt: str) -> dict[str, Any]:
        clean = " ".join(str(prompt or "").split()).strip()
        if not clean:
            return {"ok": False, "error": "prompt is empty"}
        key = re.sub(r"[^a-zA-Z0-9_-]+", "_", clean[:48].lower()).strip("_") or "custom"
        with self._lock:
            self._prompts[key] = clean
        return {"ok": True, "name": key, "prompt": clean, "amd_verified": False}

    def list_prompts(self) -> dict[str, Any]:
        with self._lock:
            keys = sorted(self._prompts.keys())
        return {
            "ok": True,
            "prompts": keys,
            "active_prompt": "warm_smile" if "warm_smile" in keys else (keys[0] if keys else None),
            "amd_verified": False,
        }

    def _resolve_prompt(self, prompt_or_key: str, clip_id: str) -> str:
        raw = str(prompt_or_key or "").strip()
        with self._lock:
            if raw and raw in self._prompts:
                return self._prompts[raw]
            if not raw and clip_id in self._prompts:
                return self._prompts[clip_id]
        if raw:
            return raw
        pretty = clip_id.replace("_", " ").strip() or "gentle natural expression"
        return f"Natural lifelike avatar {pretty}, steady camera framing and lighting."

    def find_clip_mp4(self, entity: str, clip_id: str) -> Path | None:
        slug = _sanitize_slug(entity)
        cid = _sanitize_slug(clip_id)
        names = [cid]
        for alt in (cid.replace("_", "-"), cid.replace("-", "_")):
            if alt not in names:
                names.append(alt)
        if cid.startswith("forged_"):
            stripped = cid[len("forged_") :]
            for alt in (stripped, stripped.replace("_", "-"), stripped.replace("-", "_")):
                if alt not in names:
                    names.append(alt)
        candidates: list[Path] = []
        for name in names:
            candidates.append(motion_clips_root() / slug / f"{name}.mp4")
            candidates.append(sparklive_avatars_dir() / f"{slug}-avatar" / "clips" / f"{name}.mp4")
        for cand in candidates:
            if cand.is_file() and cand.stat().st_size > 1024:
                return cand
        return None

    def read_clip_meta(self, entity: str, clip_id: str) -> dict[str, Any]:
        slug = _sanitize_slug(entity)
        cid = _sanitize_slug(clip_id)
        for name in (cid, cid.replace("_", "-"), cid.replace("-", "_")):
            meta_p = motion_clips_root() / slug / f"{name}.meta.json"
            if meta_p.is_file():
                try:
                    data = json.loads(meta_p.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except Exception:
                    pass
        return {}

    def list_variants(self, entity: str, clip_id: str) -> list[dict[str, Any]]:
        slug = _sanitize_slug(entity)
        cid = _sanitize_slug(clip_id)
        folder = motion_clips_root() / slug
        if not folder.is_dir():
            return []
        variants: list[dict[str, Any]] = []
        for p in sorted(folder.glob(f"{cid}__*.mp4")):
            if p.stat().st_size <= 1024:
                continue
            v_name = p.stem[len(cid) + 2 :]
            meta_p = p.with_suffix(".meta.json")
            meta = {}
            if meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            variants.append(
                {
                    "variant": v_name,
                    "path": str(p),
                    "renderer": str(meta.get("renderer") or "liveportrait"),
                    "duration_s": meta.get("duration_s"),
                    "frames": meta.get("frames"),
                }
            )
        return variants

    def select_variant(self, entity: str, clip_id: str, variant: str) -> dict[str, Any]:
        slug = _sanitize_slug(entity)
        cid = _sanitize_slug(clip_id)
        var = _sanitize_slug(variant)
        folder = motion_clips_root() / slug
        src = folder / f"{cid}__{var}.mp4"
        if not src.is_file():
            return {"ok": False, "error": f"variant {var!r} not found for {cid!r}"}
        dst = folder / f"{cid}.mp4"
        rollback_dir = folder / "rollback_ltx"
        rollback_p = rollback_dir / f"{cid}.mp4"
        active_meta = self.read_clip_meta(slug, cid)
        if dst.is_file() and not rollback_p.exists() and str(active_meta.get("renderer") or "ltx") == "ltx":
            rollback_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, rollback_p)
        tmp_dst = folder / f".{cid}.tmp.mp4"
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
        src_meta = src.with_suffix(".meta.json")
        if src_meta.is_file():
            shutil.copy2(src_meta, folder / f"{cid}.meta.json")
        return {"ok": True, "entity": slug, "clip_id": cid, "variant": var, "path": str(dst)}

    def rollback_clip(self, entity: str, clip_id: str) -> dict[str, Any]:
        slug = _sanitize_slug(entity)
        cid = _sanitize_slug(clip_id)
        folder = motion_clips_root() / slug
        rb = folder / "rollback_ltx" / f"{cid}.mp4"
        if not rb.is_file():
            return {"ok": False, "error": f"no LTX rollback backup for {cid!r}"}
        dst = folder / f"{cid}.mp4"
        tmp_dst = folder / f".{cid}.tmp.mp4"
        shutil.copy2(rb, tmp_dst)
        os.replace(tmp_dst, dst)
        meta = {
            "renderer": "ltx",
            "variant": "rollback",
            "rolled_back_at": int(time.time()),
            "has_ltx_rollback": True,
        }
        (folder / f"{cid}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return {"ok": True, "entity": slug, "clip_id": cid, "renderer": "ltx", "path": str(dst)}

    def preview_path(self, entity: str, clip_id: str, kind: str = "active") -> Path | None:
        slug = _sanitize_slug(entity)
        cid = _sanitize_slug(clip_id)
        folder = motion_clips_root() / slug
        k = (kind or "active").strip().lower()
        if k == "rollback":
            p = folder / "rollback_ltx" / f"{cid}.mp4"
            return p if p.is_file() else None
        if k == "master":
            m = sorted((folder / "masters").glob(f"{cid}*.mp4")) if (folder / "masters").is_dir() else []
            return m[-1] if m else None
        return self.find_clip_mp4(slug, cid)

    def list_clips(self, entity: str) -> dict[str, Any]:
        slug = _sanitize_slug(entity)
        found: dict[str, Path] = {}
        for folder in (
            motion_clips_root() / slug,
            sparklive_avatars_dir() / f"{slug}-avatar" / "clips",
        ):
            if not folder.is_dir():
                continue
            for p in sorted(folder.glob("*.mp4")):
                if "__" in p.stem:
                    continue
                if p.stat().st_size > 1024:
                    found.setdefault(p.stem.lower(), p)

        standard: list[dict[str, Any]] = []
        dynamic_clips: list[dict[str, Any]] = []
        rollback_dir = motion_clips_root() / slug / "rollback_ltx"
        for cid, path in sorted(found.items()):
            meta = self.read_clip_meta(slug, cid)
            variants = self.list_variants(slug, cid)
            entry = {
                "id": cid,
                "status": "ready",
                "title": cid.replace("_", " ").title(),
                "path": str(path),
                "renderer": str(meta.get("renderer") or "ltx"),
                "variant": meta.get("variant") or "",
                "variants": variants,
                "has_rollback": (rollback_dir / f"{cid}.mp4").is_file(),
                "meta": meta,
            }
            if cid in STANDARD_CLIP_PROMPTS:
                standard.append(entry)
            else:
                dynamic_clips.append(entry)
        return {
            "ok": True,
            "entity": slug,
            "standard": standard,
            "dynamic": {"clips": dynamic_clips},
            "amd_verified": False,
        }

    def _load_pipeline_unlocked(self) -> tuple[Any, bool]:
        import torch
        from diffusers import LTXImageToVideoPipeline, LTXVideoTransformer3DModel

        if self._unload_timer is not None:
            self._unload_timer.cancel()
            self._unload_timer = None

        model_dir = motion_model_dir()
        if not motion_forge_available():
            raise RuntimeError(f"LTX-Video weights not found in {model_dir}")

        distilled_file = model_dir / "ltxv-2b-0.9.8-distilled.safetensors"
        use_distilled = (
            os.environ.get("HALOLIVE_MOTION_DISTILLED", "1").strip() != "0"
            and distilled_file.is_file()
        )
        if not (model_dir / "model_index.json").is_file() and distilled_file.is_file():
            use_distilled = True
        want_mode = "distilled" if use_distilled else "full095"

        if self._pipe is not None and self._pipe_mode == want_mode:
            self._pipe.to("cuda")
            return self._pipe, use_distilled
        self._pipe = None

        if use_distilled and (model_dir / "model_index.json").is_file():
            transformer = LTXVideoTransformer3DModel.from_single_file(
                str(distilled_file),
                torch_dtype=torch.bfloat16,
            )
            pipe = LTXImageToVideoPipeline.from_pretrained(
                str(model_dir),
                transformer=transformer,
                torch_dtype=torch.bfloat16,
            )
        elif (model_dir / "model_index.json").is_file():
            pipe = LTXImageToVideoPipeline.from_pretrained(
                str(model_dir),
                torch_dtype=torch.bfloat16,
            )
        else:
            pipe = LTXImageToVideoPipeline.from_single_file(
                str(distilled_file),
                torch_dtype=torch.bfloat16,
            )

        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        pipe.to("cuda")
        self._pipe = pipe
        self._pipe_mode = want_mode
        return pipe, use_distilled

    def forge_clip(
        self,
        *,
        clip_id: str,
        entity: str,
        image_path: str,
        prompt: str = "",
        seed: int = 42,
        num_frames: int = 49,
        tail_blend_frames: int = 12,
        one_shot: bool = True,
        export_mp4_path: str | None = None,
        return_b64_mp4: bool = False,
        steps: int | None = None,
    ) -> dict[str, Any]:
        import torch

        slug = _sanitize_slug(entity)
        cid = _sanitize_slug(clip_id)
        if not image_path or not Path(image_path).is_file():
            raise FileNotFoundError(f"Portrait image not found: {image_path}")

        gen_frames = _snap_ltx_frames(max(49, int(num_frames)))
        prompt_text = self._resolve_prompt(prompt, cid)
        ref_u8 = load_portrait_rgb24(image_path, size=MOTION_SIZE)
        ref_pil = Image.fromarray(ref_u8, mode="RGB")

        with self._lock:
            self._active_forges += 1
            t0 = time.perf_counter()
            try:
                pipe, distilled_active = self._load_pipeline_unlocked()
                n_steps = int(
                    steps
                    or os.environ.get("HALOLIVE_MOTION_STEPS", "8" if distilled_active else "24")
                )
                guidance = float(
                    os.environ.get("HALOLIVE_MOTION_GUIDANCE", "1.0" if distilled_active else "3.0")
                )
                gen = torch.Generator(device="cuda").manual_seed(int(seed))
                with torch.inference_mode():
                    result = pipe(
                        image=ref_pil,
                        prompt=prompt_text,
                        negative_prompt=(
                            "worst quality, inconsistent motion, blurry, jittery, distorted face, "
                            "open mouth, teeth glitch, extra fingers, morphing, camera zoom"
                        ),
                        width=MOTION_SIZE,
                        height=MOTION_SIZE,
                        num_frames=gen_frames,
                        num_inference_steps=n_steps,
                        guidance_scale=guidance,
                        decode_timestep=0.05,
                        decode_noise_scale=0.025,
                        generator=gen,
                    )
                pil_frames = result.frames[0]
                raw_u8 = np.stack(
                    [
                        np.asarray(
                            ImageOps.fit(
                                f.convert("RGB"),
                                (MOTION_SIZE, MOTION_SIZE),
                                method=Image.Resampling.LANCZOS,
                            ),
                            dtype=np.uint8,
                        )
                        for f in pil_frames
                    ],
                    axis=0,
                )
                matched = match_portrait_tone(raw_u8, ref_u8)
                bookended = forward_settle_to_home(
                    matched,
                    ref_u8,
                    head_blend_frames=4,
                    tail_blend_frames=min(max(6, int(tail_blend_frames)), 10),
                )

                out_main = motion_clips_root() / slug / f"{cid}.mp4"
                write_mp4_rgb24(bookended, out_main, fps=MOTION_FPS)
                if export_mp4_path:
                    exp = Path(export_mp4_path)
                    if exp.resolve() != out_main.resolve():
                        write_mp4_rgb24(bookended, exp, fps=MOTION_FPS)

                self._last_used_at = time.monotonic()
                keep_loaded = os.environ.get("HALOLIVE_MOTION_KEEP_LOADED", "0").strip() == "1"
                unload_delay = float(os.environ.get("HALOLIVE_MOTION_IDLE_UNLOAD_S", "45.0"))
                if not keep_loaded:
                    if unload_delay <= 0.0:
                        pipe.to("cpu")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        gc.collect()
                    else:
                        self._schedule_idle_unload_unlocked(unload_delay)
                elapsed = time.perf_counter() - t0
            finally:
                self._active_forges = max(0, self._active_forges - 1)

        resp: dict[str, Any] = {
            "ok": True,
            "id": cid,
            "gesture": cid,
            "entity": slug,
            "frames": int(bookended.shape[0]),
            "duration_s": round(float(bookended.shape[0]) / float(MOTION_FPS), 2),
            "steps": n_steps,
            "elapsed_s": round(elapsed, 2),
            "export_mp4_path": str(export_mp4_path or out_main),
            "amd_verified": False,
        }
        if return_b64_mp4:
            resp["b64_mp4"] = base64.b64encode(out_main.read_bytes()).decode("ascii")
        return resp
