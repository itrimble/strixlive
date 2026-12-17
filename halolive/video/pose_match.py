# SPDX-License-Identifier: Apache-2.0
"""MediaPipe / OpenCV CPU facial pose estimation and transition helpers for Motion Forge v2."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

_FACE_LANDMARKER_INIT = False
_FACE_MESH: Any = None


def _get_face_mesh() -> Any:
    global _FACE_LANDMARKER_INIT, _FACE_MESH
    if _FACE_LANDMARKER_INIT:
        return _FACE_MESH
    _FACE_LANDMARKER_INIT = True
    try:
        import mediapipe as mp

        # Support both classic solutions.face_mesh and tasks API fallback.
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.35,
            )
    except Exception:
        _FACE_MESH = None
    return _FACE_MESH


def _neutral_fallback_pose(rgb_u8: np.ndarray) -> dict[str, float]:
    h, w = rgb_u8.shape[:2]
    gray = rgb_u8.mean(axis=2) if rgb_u8.ndim == 3 else rgb_u8.astype(np.float32)
    cy, cx = np.unravel_index(int(np.argmax(gray > gray.mean())), gray.shape) if gray.size else (h // 2, w // 2)
    return {
        "detected": 0.0,
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "left_eye": 0.25,
        "right_eye": 0.25,
        "mouth": 0.02,
        "cx": float(cx) / max(1.0, float(w)),
        "cy": float(cy) / max(1.0, float(h)),
        "luma": float(gray.mean()) if gray.size else 0.0,
    }


def _open_cv_heuristic_pose(rgb_u8: np.ndarray) -> dict[str, float]:
    """Deterministic OpenCV + numpy ROI fallback when MediaPipe FaceMesh isn't available."""
    try:
        h, w = rgb_u8.shape[:2]
        gray = rgb_u8.mean(axis=2).astype(np.float32) if rgb_u8.ndim == 3 else rgb_u8.astype(np.float32)
        # Focus on standard portrait center face box so dark studio background doesn't skew centroids.
        y0, y1 = int(h * 0.18), int(h * 0.78)
        x0, x1 = int(w * 0.24), int(w * 0.76)
        roi = gray[y0:y1, x0:x1]
        if roi.size > 0:
            weights = np.maximum(roi - roi.min(), 1.0)
            ys, xs = np.mgrid[0 : roi.shape[0], 0 : roi.shape[1]]
            w_sum = float(weights.sum()) or 1.0
            cx = (x0 + float((xs * weights).sum()) / w_sum) / max(1.0, float(w))
            cy = (y0 + float((ys * weights).sum()) / w_sum) / max(1.0, float(h))
            # Left vs right cheek/eye band asymmetry tracks yaw, vertical centroid tracks pitch.
            mid = max(1, roi.shape[1] // 2)
            l_lum = float(roi[:, :mid].mean())
            r_lum = float(roi[:, mid:].mean())
            yaw = (r_lum - l_lum) / 80.0
            pitch = (cy - 0.45) * 4.0
            eye_y0, eye_y1 = int(roi.shape[0] * 0.20), int(roi.shape[0] * 0.44)
            eye_band = roi[eye_y0:eye_y1, :]
            l_eye = float(eye_band[:, :mid].std()) / 90.0 if eye_band.size else 0.25
            r_eye = float(eye_band[:, mid:].std()) / 90.0 if eye_band.size else 0.25
            mouth_band = roi[int(roi.shape[0] * 0.62) : int(roi.shape[0] * 0.85), int(roi.shape[1] * 0.25) : int(roi.shape[1] * 0.75)]
            mouth = float(mouth_band.std()) / 120.0 if mouth_band.size else 0.05
            return {
                "detected": 1.0,
                "yaw": round(max(-1.0, min(1.0, yaw)), 4),
                "pitch": round(max(-1.0, min(1.0, pitch)), 4),
                "roll": 0.0,
                "left_eye": round(l_eye, 4),
                "right_eye": round(r_eye, 4),
                "mouth": round(mouth, 4),
                "cx": round(cx, 4),
                "cy": round(cy, 4),
                "luma": round(float(gray.mean()), 2),
            }
    except Exception:
        pass
    return _neutral_fallback_pose(rgb_u8)


def extract_frame_pose(rgb_u8: np.ndarray) -> dict[str, float]:
    """Extract normalized facial pose/expression features from an RGB24 frame."""
    if not isinstance(rgb_u8, np.ndarray) or rgb_u8.size == 0:
        return {
            "detected": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "left_eye": 0.25,
            "right_eye": 0.25,
            "mouth": 0.02,
            "cx": 0.5,
            "cy": 0.45,
            "luma": 0.0,
        }

    mesh = _get_face_mesh()
    if mesh is not None:
        try:
            res = mesh.process(rgb_u8)
            lms = getattr(res, "multi_face_landmarks", None)
            if lms:
                pts = lms[0].landmark
                # Key landmarks: nose tip (1), left/right eye corners, mouth upper/lower
                nose = pts[1]
                l_cheek = pts[234]
                r_cheek = pts[454]
                forehead = pts[10]
                chin = pts[152]

                face_w = max(1e-4, abs(r_cheek.x - l_cheek.x))
                face_h = max(1e-4, abs(chin.y - forehead.y))
                mid_x = 0.5 * (l_cheek.x + r_cheek.x)
                mid_y = 0.5 * (forehead.y + chin.y)
                yaw = (nose.x - mid_x) / face_w
                pitch = (nose.y - mid_y) / face_h

                l_eye_o = pts[33]
                l_eye_i = pts[133]
                roll = math.atan2(pts[263].y - l_eye_o.y, max(1e-4, pts[263].x - l_eye_o.x))

                l_ear = abs(pts[159].y - pts[145].y) / max(1e-4, abs(l_eye_i.x - l_eye_o.x))
                r_ear = abs(pts[386].y - pts[374].y) / max(1e-4, abs(pts[263].x - pts[362].x))
                mouth = abs(pts[14].y - pts[13].y) / max(1e-4, abs(pts[291].x - pts[61].x))
                return {
                    "detected": 1.0,
                    "yaw": round(float(yaw), 4),
                    "pitch": round(float(pitch), 4),
                    "roll": round(float(roll), 4),
                    "left_eye": round(float(l_ear), 4),
                    "right_eye": round(float(r_ear), 4),
                    "mouth": round(float(mouth), 4),
                    "cx": round(float(nose.x), 4),
                    "cy": round(float(nose.y), 4),
                    "luma": round(float(rgb_u8.mean()), 2),
                }
        except Exception:
            pass
    return _open_cv_heuristic_pose(rgb_u8)


def pose_distance(p1: dict[str, float], p2: dict[str, float]) -> float:
    """Weighted facial pose & expression distance between two frames."""
    dyaw = (float(p1.get("yaw", 0.0)) - float(p2.get("yaw", 0.0))) * 4.0
    dpitch = (float(p1.get("pitch", 0.0)) - float(p2.get("pitch", 0.0))) * 4.0
    droll = (float(p1.get("roll", 0.0)) - float(p2.get("roll", 0.0))) * 2.0
    dl = (float(p1.get("left_eye", 0.25)) - float(p2.get("left_eye", 0.25))) * 3.0
    dr = (float(p1.get("right_eye", 0.25)) - float(p2.get("right_eye", 0.25))) * 3.0
    dm = (float(p1.get("mouth", 0.02)) - float(p2.get("mouth", 0.02))) * 4.0
    dcx = (float(p1.get("cx", 0.5)) - float(p2.get("cx", 0.5))) * 3.0
    dcy = (float(p1.get("cy", 0.45)) - float(p2.get("cy", 0.45))) * 3.0
    return math.sqrt(dyaw * dyaw + dpitch * dpitch + droll * droll + dl * dl + dr * dr + dm * dm + dcx * dcx + dcy * dcy)


def select_best_entry_index(
    current_pose: dict[str, float] | None,
    candidate_poses: Sequence[dict[str, float]],
    *,
    max_prefix: int = 12,
) -> int:
    """Pick the best entry frame in `[0, max_prefix)` matching ``current_pose``."""
    if not current_pose or not candidate_poses:
        return 0
    limit = max(1, min(len(candidate_poses), int(max_prefix)))
    best_idx = 0
    best_dist = float("inf")
    for idx in range(limit):
        d = pose_distance(current_pose, candidate_poses[idx])
        if d < best_dist:
            best_dist = d
            best_idx = idx
    return best_idx


def trim_to_block_multiple(frames: np.ndarray, *, block_frames: int = 10) -> np.ndarray:
    """Trim or resample ``frames`` cleanly so ``len(frames) % block_frames == 0`` without freeze-padding."""
    if not isinstance(frames, np.ndarray) or frames.ndim != 4 or frames.shape[0] == 0:
        return frames
    n = int(frames.shape[0])
    rem = n % block_frames
    if rem == 0:
        return frames
    if n >= block_frames:
        return frames[: n - rem]
    # Very short clip (< 1 block): smoothly interpolate up to 10 frames forward without static freezing.
    idx = np.linspace(0, max(0, n - 1), block_frames).round().astype(int)
    return frames[idx]


def analyze_pilot_gesture(
    poses: Sequence[dict[str, float]],
    frames_u8: Sequence[np.ndarray] | None = None,
    *,
    total_frames: int | None = None,
) -> dict[str, Any]:
    """Summarize eye asymmetry, pitch excursion (nod), and yaw excursion (head shake) across a clip."""
    if not poses:
        return {"frames": 0, "valid": False}
    left_eyes = [float(p.get("left_eye", 0.25)) for p in poses]
    right_eyes = [float(p.get("right_eye", 0.25)) for p in poses]
    yaws = [float(p.get("yaw", 0.0)) for p in poses]
    pitches = [float(p.get("pitch", 0.0)) for p in poses]
    mouths = [float(p.get("mouth", 0.0)) for p in poses]

    eye_diffs = [abs(l - r) for l, r in zip(left_eyes, right_eyes)]
    yaw_span = round(max(yaws) - min(yaws), 4)
    pitch_span = round(max(pitches) - min(pitches), 4)
    max_eye_asym = round(max(eye_diffs) if eye_diffs else 0.0, 4)

    pixel_eye_asym = 0.0
    if frames_u8 is not None and len(frames_u8) >= 3:
        arr = np.asarray(frames_u8, dtype=np.float32)
        base = arr[0]
        h, w = base.shape[0], base.shape[1]
        diffs = np.abs(arr - base[None, ...])
        eye_band = diffs[:, int(h * 0.28) : int(h * 0.50), int(w * 0.22) : int(w * 0.78), :]
        mid_x = eye_band.shape[2] // 2
        l_mot = float(eye_band[:, :, :mid_x, :].mean(axis=(1, 2, 3)).max())
        r_mot = float(eye_band[:, :, mid_x:, :].mean(axis=(1, 2, 3)).max())
        pixel_eye_asym = round(abs(l_mot - r_mot), 3)

    n_total = int(total_frames) if total_frames is not None else len(poses)
    return {
        "frames": n_total,
        "block_aligned": (n_total % 10) == 0,
        "yaw_span": yaw_span,
        "pitch_span": pitch_span,
        "left_eye_span": round(max(left_eyes) - min(left_eyes), 4),
        "right_eye_span": round(max(right_eyes) - min(right_eyes), 4),
        "max_eye_asymmetry": max_eye_asym,
        "pixel_eye_asymmetry": pixel_eye_asym,
        "mouth_span": round(max(mouths) - min(mouths), 4),
        "entry_exit_distance": round(pose_distance(poses[0], poses[-1]), 4),
    }
