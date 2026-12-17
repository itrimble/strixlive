# SPDX-License-Identifier: Apache-2.0
"""Motion Forge v2: Performance-driven LivePortrait library, template extractor & renderer."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from halolive.video.motion_forge import (
    MOTION_FPS,
    MOTION_SIZE,
    _sanitize_slug,
    motion_clips_root,
    read_mp4_rgb24,
)
from halolive.video.pose_match import analyze_pilot_gesture, extract_frame_pose

PERFORMANCE_CATEGORIES = (
    "neutral",
    "listening",
    "thinking",
    "happiness",
    "gestures",
    "personality",
)

# Default bundled LivePortrait templates mapped to HaloLive performance library IDs.
_DEFAULT_BUNDLED_MAP: tuple[dict[str, str], ...] = (
    {"id": "wink", "title": "Quick Wink", "category": "gestures", "clip_id": "wink", "rel_path": "wink.pkl", "region": "eyes"},
    {"id": "head_shake", "title": "Polite Head Shake", "category": "gestures", "clip_id": "head-shake", "rel_path": "shake_face.pkl", "region": "pose"},
    {"id": "nod_soft", "title": "Attentive Nod", "category": "gestures", "clip_id": "nod", "rel_path": "d10.mp4", "region": "pose"},
    {"id": "warm_smile", "title": "Warm Smile", "category": "happiness", "clip_id": "smile", "rel_path": "laugh.pkl", "region": "exp"},
    {"id": "laugh", "title": "Genuine Laugh", "category": "happiness", "clip_id": "laugh", "rel_path": "laugh.pkl", "region": "all"},
    {"id": "idle_warm", "title": "Calm Presence", "category": "neutral", "clip_id": "idle-warm", "rel_path": "d2.pkl", "region": "all"},
    {"id": "idle_breath", "title": "Soft Breathing", "category": "neutral", "clip_id": "idle-breath", "rel_path": "d2.pkl", "region": "all"},
    {"id": "idle_curious", "title": "Curious Listening", "category": "listening", "clip_id": "idle-curious", "rel_path": "shy.pkl", "region": "all"},
    {"id": "idle_think", "title": "Thoughtful Recall", "category": "thinking", "clip_id": "idle-think", "rel_path": "aggrieved.pkl", "region": "all"},
    {"id": "idle_smug", "title": "Amused Half-Smile", "category": "personality", "clip_id": "idle-smug", "rel_path": "open_lip.pkl", "region": "all"},
)


def liveportrait_root() -> Path:
    raw = os.environ.get("HALOLIVE_LIVEPORTRAIT_ROOT", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path(__file__).resolve().parents[2] / "weights" / "liveportrait-src"


def liveportrait_python() -> Path:
    raw = os.environ.get("HALOLIVE_LIVEPORTRAIT_PYTHON", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path(__file__).resolve().parents[2] / ".venv-liveportrait" / "bin" / "python"


def performances_root() -> Path:
    raw = os.environ.get("HALOLIVE_PERFORMANCES_DIR", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path.home() / ".config" / "halolive" / "performances"


def liveportrait_available() -> bool:
    if os.environ.get("HALOLIVE_LIVEPORTRAIT", "1").strip() == "0":
        return False
    src = liveportrait_root()
    py = liveportrait_python()
    wdir = src / "pretrained_weights" / "liveportrait" / "base_models"
    return (
        py.is_file()
        and (src / "src" / "live_portrait_pipeline.py").is_file()
        and (wdir / "spade_generator.pth").is_file()
    )


def _index_path() -> Path:
    return performances_root() / "index.json"


def _load_index() -> dict[str, Any]:
    p = _index_path()
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("performances"), list):
                return data
        except Exception:
            pass
    return {"performances": []}


def _save_index(data: dict[str, Any]) -> None:
    p = _index_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def bootstrap_bundled_performances() -> list[dict[str, Any]]:
    """Register LivePortrait's bundled human driving performances if index is empty or missing defaults."""
    data = _load_index()
    existing_ids = {str(it.get("id")) for it in data["performances"] if isinstance(it, dict)}
    drv_dir = liveportrait_root() / "assets" / "examples" / "driving"
    added = False
    if drv_dir.is_dir():
        for spec in _DEFAULT_BUNDLED_MAP:
            if spec["id"] in existing_ids:
                continue
            cand = drv_dir / spec["rel_path"]
            if not cand.is_file():
                continue
            data["performances"].append(
                {
                    "id": spec["id"],
                    "title": spec["title"],
                    "category": spec["category"],
                    "clip_id": spec["clip_id"],
                    "driving_path": str(cand),
                    "animation_region": spec["region"],
                    "source": "bundled_liveportrait",
                    "created_at": int(time.time()),
                }
            )
            added = True
    if added or not _index_path().is_file():
        _save_index(data)
    return list(data["performances"])


def list_performances() -> list[dict[str, Any]]:
    return bootstrap_bundled_performances()


def import_performance(
    *,
    title: str,
    category: str = "gestures",
    clip_id: str = "",
    file_path: str = "",
    b64_mp4: str = "",
    animation_region: str = "all",
    take: int = 1,
) -> dict[str, Any]:
    """Import a consenting performer video (.mp4/.pkl) into the reusable performance library."""
    cat = str(category or "gestures").strip().lower()
    if cat not in PERFORMANCE_CATEGORIES:
        cat = "gestures"
    clean_title = str(title or clip_id or "custom_take").strip()[:80]
    slug = _sanitize_slug(f"{clean_title}_t{int(take)}")
    dest_dir = performances_root() / cat
    dest_dir.mkdir(parents=True, exist_ok=True)

    src_p = Path(os.path.expanduser(file_path)) if file_path.strip() else None
    if src_p is not None and src_p.is_file():
        dest_p = dest_dir / f"{slug}{src_p.suffix.lower() or '.mp4'}"
        shutil.copy2(src_p, dest_p)
    elif b64_mp4.strip():
        dest_p = dest_dir / f"{slug}.mp4"
        dest_p.write_bytes(base64.b64decode(b64_mp4.strip()))
    else:
        return {"ok": False, "error": "Provide an existing file_path or b64_mp4 recording."}

    entry = {
        "id": slug,
        "title": clean_title,
        "category": cat,
        "clip_id": _sanitize_slug(clip_id) if clip_id else slug,
        "driving_path": str(dest_p),
        "animation_region": animation_region if animation_region in ("all", "exp", "pose", "eyes", "lip") else "all",
        "take": int(take),
        "source": "recorded_import",
        "created_at": int(time.time()),
    }
    data = _load_index()
    data["performances"] = [p for p in data["performances"] if p.get("id") != slug]
    data["performances"].append(entry)
    _save_index(data)
    return {"ok": True, "performance": entry, "amd_verified": False}


def resolve_highres_portrait(entity: str, fallback_image_path: str = "") -> Path | None:
    """Prefer entity's high-resolution original portrait when available."""
    from halolive.engine.entities import entities_dir, resolve_entity

    slug = _sanitize_slug(entity)
    ed = entities_dir() / slug
    for name in ("portrait_orig.png", "portrait_orig.jpg", "portrait_orig.jpeg", "portrait.png", "portrait.jpg"):
        p = ed / name
        if p.is_file():
            return p
    info = resolve_entity(slug)
    if info and info.get("portrait") and Path(str(info["portrait"])).is_file():
        return Path(str(info["portrait"]))
    if fallback_image_path and Path(fallback_image_path).is_file():
        return Path(fallback_image_path)
    return None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def render_liveportrait_clip(
    *,
    entity: str,
    clip_id: str,
    performance_id: str = "",
    driving_path: str = "",
    variant: str = "lp_v1",
    driving_multiplier: float = 1.0,
    animation_region: str = "",
    activate: bool = True,
    force_cpu: bool = False,
    source_image: str = "",
) -> dict[str, Any]:
    """Render a pose-matched LivePortrait clip into masters + 512x512 playback copy."""
    if not liveportrait_available():
        return {"ok": False, "error": "LivePortrait weights or .venv-liveportrait not installed", "amd_verified": False}

    slug = _sanitize_slug(entity)
    cid = _sanitize_slug(clip_id)
    var = _sanitize_slug(variant or "lp_v1")

    perfs = list_performances()
    perf = None
    if performance_id:
        perf = next((p for p in perfs if p.get("id") == performance_id), None)
    if perf is None and not driving_path:
        perf = next(
            (p for p in perfs if p.get("clip_id") in (cid, cid.replace("_", "-"), cid.replace("-", "_"))),
            None,
        )
    if perf is None and not driving_path and perfs:
        perf = perfs[0]

    drv = Path(os.path.expanduser(driving_path)) if driving_path else (
        Path(str(perf["driving_path"])) if perf else None
    )
    if drv is None or not drv.is_file():
        return {"ok": False, "error": f"Driving performance not found for {cid!r}", "amd_verified": False}

    src_portrait = resolve_highres_portrait(slug, fallback_image_path=source_image)
    if src_portrait is None:
        return {"ok": False, "error": f"Source portrait not found for entity {slug!r}", "amd_verified": False}

    region = animation_region or (str(perf.get("animation_region") or "all") if perf else "all")
    clip_dir = motion_clips_root() / slug
    master_out = clip_dir / "masters" / f"{cid}__{var}.mp4"
    variant_out = clip_dir / f"{cid}__{var}.mp4"
    active_out = clip_dir / f"{cid}.mp4"
    rollback_out = clip_dir / "rollback_ltx" / f"{cid}.mp4"

    # Preserve existing non-LivePortrait clip for instant rollback.
    if activate and active_out.is_file() and not rollback_out.exists():
        rollback_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(active_out, rollback_out)

    worker_script = Path(__file__).resolve().with_name("_liveportrait_worker.py")
    out_template = (
        performances_root() / "templates" / f"{_sanitize_slug(perf['id']) if perf else cid}.pkl"
        if drv.suffix.lower() != ".pkl"
        else None
    )
    job = {
        "liveportrait_root": str(liveportrait_root()),
        "source": str(src_portrait),
        "driving": str(drv),
        "out_master": str(master_out),
        "out_playback": str(variant_out),
        "out_template": str(out_template) if out_template else "",
        "driving_multiplier": float(driving_multiplier),
        "animation_region": region,
        "relative_motion": True,
        "force_cpu": bool(force_cpu),
        "tail_blend_frames": 6,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(job, tf)
        job_path = Path(tf.name)

    try:
        proc = subprocess.run(
            [str(liveportrait_python()), str(worker_script), "--job", str(job_path)],
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
    finally:
        try:
            job_path.unlink()
        except OSError:
            pass

    if proc.returncode != 0 or not variant_out.is_file():
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout or f"worker exit {proc.returncode}")[-500:],
            "amd_verified": False,
        }

    worker_res = {}
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                worker_res = json.loads(line)
                break
            except Exception:
                pass

    # Extract lightweight pose & pilot verification telemetry on playback copy.
    frames_bytes = read_mp4_rgb24(variant_out, size=MOTION_SIZE)
    import numpy as np

    frames_np = [np.frombuffer(b, dtype=np.uint8).reshape(MOTION_SIZE, MOTION_SIZE, 3) for b in frames_bytes]
    step = max(1, len(frames_np) // 24)
    sampled_poses = [extract_frame_pose(frames_np[i]) for i in range(0, len(frames_np), step)]
    gesture_stats = analyze_pilot_gesture(sampled_poses, frames_np[::step], total_frames=len(frames_bytes))

    if activate:
        tmp_active = clip_dir / f".{cid}.tmp.mp4"
        shutil.copy2(variant_out, tmp_active)
        os.replace(tmp_active, active_out)

    meta = {
        "renderer": "liveportrait",
        "device": worker_res.get("device") or "rocm",
        "entity": slug,
        "clip_id": cid,
        "variant": var,
        "performance_id": perf.get("id") if perf else "",
        "driving_path": str(drv),
        "animation_region": region,
        "driving_multiplier": float(driving_multiplier),
        "source_portrait": str(src_portrait),
        "source_portrait_sha256": _file_sha256(src_portrait)[:16],
        "frames": len(frames_bytes),
        "fps": MOTION_FPS,
        "duration_s": round(len(frames_bytes) / float(MOTION_FPS), 2),
        "master_path": str(master_out),
        "master_size": worker_res.get("master_size"),
        "playback_size": [MOTION_SIZE, MOTION_SIZE],
        "pose_matched": True,
        "entry_pose": sampled_poses[0] if sampled_poses else {},
        "exit_pose": sampled_poses[-1] if sampled_poses else {},
        "quality": gesture_stats,
        "has_ltx_rollback": rollback_out.is_file(),
        "elapsed_s": worker_res.get("elapsed_s"),
        "created_at": int(time.time()),
    }
    variant_out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if activate:
        (clip_dir / f"{cid}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "entity": slug,
        "clip_id": cid,
        "variant": var,
        "renderer": "liveportrait",
        "frames": len(frames_bytes),
        "duration_s": meta["duration_s"],
        "elapsed_s": worker_res.get("elapsed_s"),
        "device": meta["device"],
        "has_ltx_rollback": meta["has_ltx_rollback"],
        "quality": gesture_stats,
        "path": str(active_out if activate else variant_out),
        "amd_verified": False,
    }
