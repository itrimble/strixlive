# SPDX-License-Identifier: Apache-2.0
"""Continuous low-Hz CPU visual presence, gaze, head-gesture, and NPU ambient scene tracker.

Primary backend: MediaPipe ``FaceLandmarker`` (3.6 MB XNNPACK CPU, 0% GPU, ~8-12 ms/frame)
extracting 478 landmarks, 3D head pose yaw/pitch (true gaze direction), ARKit smile
blendshapes (``mouthSmileLeft``/``mouthSmileRight``), and nose-trajectory nod/shake gestures.
Falls back cleanly to OpenCV Haar cascades when the ``.task`` model is absent.

Triggers event-driven XDNA2 NPU ``qwen3.5:2b`` ambient scene glances (0% iGPU) only on
meaningful visual changes or caller arrival.
"""

from __future__ import annotations

import base64
import math
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np


def default_face_landmarker_path() -> Path:
    raw = os.environ.get("HALOLIVE_FACE_LANDMARKER_MODEL", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parents[2] / "weights" / "mediapipe" / "face_landmarker.task"


def _decode_rgb_frame(frame: bytes | str | np.ndarray) -> np.ndarray | None:
    """Decode base64 JPEG/PNG, raw image bytes, or uint8 RGB array into HxWx3 uint8 RGB."""
    if isinstance(frame, np.ndarray):
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            return np.ascontiguousarray(arr[:, :, :3])
        return None
    raw = b""
    if isinstance(frame, str):
        clean = frame.strip()
        if not clean:
            return None
        if "," in clean[:64]:
            clean = clean.split(",", 1)[1]
        try:
            raw = base64.b64decode(clean)
        except Exception:
            return None
    elif isinstance(frame, (bytes, bytearray)):
        raw = bytes(frame)
    if not raw:
        return None
    try:
        import cv2

        buf = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        try:
            import io
            from PIL import Image

            return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
        except Exception:
            return None


def _detect_oscillation(vals: list[float], *, min_amp: float) -> bool:
    """Return True if a short time-series has >=2 direction reversals above min_amp."""
    if len(vals) < 5:
        return False
    span = max(vals) - min(vals)
    if span < min_amp:
        return False
    deltas = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    signs = [1 if d > (min_amp * 0.18) else (-1 if d < -(min_amp * 0.18) else 0) for d in deltas]
    nz = [s for s in signs if s != 0]
    if len(nz) < 3:
        return False
    flips = sum(1 for i in range(len(nz) - 1) if nz[i] != nz[i + 1])
    return flips >= 2


def _yaw_pitch_from_matrix(mat: np.ndarray) -> tuple[float, float]:
    """Extract approximate (yaw_deg, pitch_deg) from MediaPipe 4x4 facial transform matrix."""
    r = np.asarray(mat, dtype=np.float64)
    if r.shape != (4, 4):
        return 0.0, 0.0
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    yaw = math.degrees(math.atan2(-r[2, 0], max(sy, 1e-6)))
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    return round(yaw, 1), round(pitch, 1)


class VisualPresenceTracker:
    """CPU-only visual presence, gaze, smile, nod/shake, and NPU ambient scene cache."""

    def __init__(
        self,
        *,
        npu_cooldown_s: float | None = None,
        scene_change_threshold: float = 0.20,
        npu_describer: Callable[[str, str], str] | None = None,
        landmarker_path: str | Path | None = None,
    ) -> None:
        self.npu_cooldown_s = float(
            npu_cooldown_s
            if npu_cooldown_s is not None
            else os.environ.get("HALOLIVE_AMBIENT_NPU_COOLDOWN_S", "18.0")
        )
        self.scene_change_threshold = float(scene_change_threshold)
        self._npu_describer = npu_describer
        self._landmarker_path = (
            Path(landmarker_path).expanduser() if landmarker_path else default_face_landmarker_path()
        )
        self._lock = threading.Lock()
        self._mp: Any = None
        self._landmarker: Any = None
        self._face_cascade: Any = None
        self._eye_cascade: Any = None
        self._smile_cascade: Any = None
        self._detector_init = False
        self._detector_kind = "none"

        self._prev_thumb: np.ndarray | None = None
        self._face_history: deque[tuple[float, float, float]] = deque(maxlen=16)  # (t, cx, cy)
        self._user_present = False
        self._last_present_at = 0.0
        self._looking_at_avatar = False
        self._smile_score = 0.0
        self._head_yaw_deg = 0.0
        self._head_pitch_deg = 0.0
        self._head_gesture = "none"
        self._head_gesture_at = 0.0
        self._scene_delta = 0.0
        self._frames_processed = 0
        self._last_frame_ms: float | None = None
        self._last_observed_at = 0.0

        # Ambient XDNA2 NPU scene glance state (0% iGPU)
        self._ambient_scene_note = ""
        self._ambient_scene_at = 0.0
        self._ambient_npu_calls = 0
        self._ambient_npu_busy = False
        self._last_npu_attempt_at = 0.0

    def _ensure_detector(self) -> None:
        if self._detector_init:
            return
        self._detector_init = True
        # 1) Primary: MediaPipe FaceLandmarker (478 landmarks + 52 blendshapes + 3D pose, 0% GPU)
        if self._landmarker_path.is_file():
            try:
                os.environ.setdefault("GLOG_minloglevel", "2")
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
                os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")
                import mediapipe as mp
                from mediapipe.tasks import python as mp_py
                from mediapipe.tasks.python import vision as mp_vis

                opts = mp_vis.FaceLandmarkerOptions(
                    base_options=mp_py.BaseOptions(model_asset_path=str(self._landmarker_path)),
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                    num_faces=1,
                )
                self._landmarker = mp_vis.FaceLandmarker.create_from_options(opts)
                self._mp = mp
                self._detector_kind = "mediapipe_face_landmarker"
                return
            except Exception:
                self._landmarker = None

        # 2) Fallback: OpenCV Haar cascades (OpenCV 4.x builds)
        try:
            import cv2

            if hasattr(cv2, "CascadeClassifier"):
                data_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
                if data_dir:
                    face_p = os.path.join(data_dir, "haarcascade_frontalface_default.xml")
                    eye_p = os.path.join(data_dir, "haarcascade_eye.xml")
                    smile_p = os.path.join(data_dir, "haarcascade_smile.xml")
                    if os.path.isfile(face_p):
                        self._face_cascade = cv2.CascadeClassifier(face_p)
                        self._detector_kind = "opencv_haar"
                    if os.path.isfile(eye_p):
                        self._eye_cascade = cv2.CascadeClassifier(eye_p)
                    if os.path.isfile(smile_p):
                        self._smile_cascade = cv2.CascadeClassifier(smile_p)
        except Exception:
            pass

    def observe_frame(
        self,
        frame: bytes | str | np.ndarray,
        *,
        frame_b64: str | None = None,
        allow_npu_glance: bool = True,
    ) -> dict[str, Any]:
        """Process one webcam frame on CPU (~5-12 ms) and optionally trigger an async NPU glance."""
        t0 = time.perf_counter()
        rgb = _decode_rgb_frame(frame)
        if rgb is None:
            return {"ok": False, "error": "invalid_frame"}

        now = time.time()
        h, w = rgb.shape[:2]
        target_w = 320
        if w > target_w:
            scale = target_w / float(w)
            target_h = max(16, int(round(h * scale)))
            try:
                import cv2

                small = np.ascontiguousarray(cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA))
            except Exception:
                step = max(1, w // target_w)
                small = np.ascontiguousarray(rgb[::step, ::step])
        else:
            small = np.ascontiguousarray(rgb)
        sh, sw = small.shape[:2]
        gray = (
            (0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2])
            .astype(np.uint8)
        )

        ty = max(1, sh // 24)
        tx = max(1, sw // 32)
        thumb = gray[::ty, ::tx][:24, :32].astype(np.float32) / 255.0

        self._ensure_detector()
        face_center: tuple[float, float] | None = None
        looking = False
        smile_score = 0.0
        yaw_deg = 0.0
        pitch_deg = 0.0

        if self._landmarker is not None and self._mp is not None:
            try:
                mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=small)
                res = self._landmarker.detect(mp_img)
                if res.face_landmarks:
                    lms = res.face_landmarks[0]
                    # Nose tip landmark index 1 gives stable normalized (x, y) head anchor
                    nose = lms[1] if len(lms) > 1 else lms[0]
                    face_center = (float(nose.x), float(nose.y))
                    if res.facial_transformation_matrixes:
                        yaw_deg, pitch_deg = _yaw_pitch_from_matrix(res.facial_transformation_matrixes[0])
                    if res.face_blendshapes:
                        bs = {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
                        smile_score = round(
                            0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)), 3
                        )
                    looking = abs(yaw_deg) <= 24.0 and abs(pitch_deg) <= 22.0
            except Exception:
                face_center = None
        elif self._face_cascade is not None:
            try:
                faces = self._face_cascade.detectMultiScale(
                    gray, scaleFactor=1.18, minNeighbors=4, minSize=(36, 36)
                )
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                    cx_norm = (fx + fw * 0.5) / float(max(1, sw))
                    cy_norm = (fy + fh * 0.5) / float(max(1, sh))
                    face_center = (cx_norm, cy_norm)
                    centered = 0.22 <= cx_norm <= 0.78 and 0.15 <= cy_norm <= 0.85
                    roi = gray[fy : fy + fh, fx : fx + fw]
                    eyes_found = 0
                    if self._eye_cascade is not None and roi.size > 0:
                        upper = roi[: max(1, int(fh * 0.6)), :]
                        eyes = self._eye_cascade.detectMultiScale(
                            upper, scaleFactor=1.15, minNeighbors=3, minSize=(10, 10)
                        )
                        eyes_found = len(eyes)
                    looking = bool(centered and (eyes_found >= 1 or fw >= sw * 0.18))
                    if self._smile_cascade is not None and roi.size > 0:
                        lower = roi[int(fh * 0.5) :, :]
                        smiles = self._smile_cascade.detectMultiScale(
                            lower, scaleFactor=1.35, minNeighbors=12, minSize=(18, 12)
                        )
                        if len(smiles) > 0:
                            best_sw = max(int(s[2]) for s in smiles)
                            smile_score = round(min(1.0, max(0.35, best_sw / float(max(1, fw)))), 3)
            except Exception:
                face_center = None

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trigger_npu = False
        raw_b64 = frame_b64 if isinstance(frame_b64, str) and frame_b64 else (
            frame if isinstance(frame, str) else None
        )

        with self._lock:
            if self._prev_thumb is not None and self._prev_thumb.shape == thumb.shape:
                scene_delta = float(np.mean(np.abs(thumb - self._prev_thumb)))
            else:
                scene_delta = 1.0
            self._prev_thumb = thumb
            self._scene_delta = round(scene_delta, 4)

            was_present = self._user_present
            if face_center is not None:
                cx, cy = face_center
                self._face_history.append((now, cx, cy))
                self._user_present = True
                self._last_present_at = now
                self._looking_at_avatar = looking
                self._smile_score = smile_score
                self._head_yaw_deg = yaw_deg
                self._head_pitch_deg = pitch_deg

                while self._face_history and (now - self._face_history[0][0]) > 1.6:
                    self._face_history.popleft()
                ys = [p[2] for p in self._face_history]
                xs = [p[1] for p in self._face_history]
                if _detect_oscillation(ys, min_amp=0.025):
                    self._head_gesture = "nod"
                    self._head_gesture_at = now
                elif _detect_oscillation(xs, min_amp=0.035):
                    self._head_gesture = "shake"
                    self._head_gesture_at = now
                elif (now - self._head_gesture_at) > 2.5:
                    self._head_gesture = "none"
            else:
                if (now - self._last_present_at) > 4.0:
                    self._user_present = False
                    self._looking_at_avatar = False
                    self._smile_score = 0.0
                if (now - self._head_gesture_at) > 2.5:
                    self._head_gesture = "none"

            self._frames_processed += 1
            self._last_frame_ms = dt_ms
            self._last_observed_at = now

            arrived = self._user_present and not was_present
            stale_note = (now - self._ambient_scene_at) > 45.0
            if (
                allow_npu_glance
                and raw_b64
                and not self._ambient_npu_busy
                and (now - self._last_npu_attempt_at) >= self.npu_cooldown_s
                and (arrived or scene_delta >= self.scene_change_threshold or (self._user_present and stale_note))
            ):
                self._ambient_npu_busy = True
                self._last_npu_attempt_at = now
                trigger_npu = True

            snapshot = {
                "ok": True,
                "detector": self._detector_kind,
                "user_present": self._user_present,
                "looking_at_avatar": self._looking_at_avatar,
                "smile_score": self._smile_score,
                "head_yaw_deg": self._head_yaw_deg,
                "head_pitch_deg": self._head_pitch_deg,
                "head_gesture": self._head_gesture,
                "scene_delta": self._scene_delta,
                "latency_ms": dt_ms,
                "npu_triggered": trigger_npu,
                "ambient_scene_note": self._ambient_scene_note,
            }

        if trigger_npu and raw_b64:
            self._spawn_ambient_npu_glance(raw_b64)
        return snapshot

    def _spawn_ambient_npu_glance(self, image_b64: str) -> None:
        prompt = (
            "Briefly describe the caller's setting, lighting, posture, or any object held up "
            "in one concise factual sentence (max 22 words)."
        )

        def _run() -> None:
            try:
                if self._npu_describer is not None:
                    desc = str(self._npu_describer(image_b64, prompt) or "").strip()
                else:
                    from halolive.engine.npu_sidecar import npu_describe_image, npu_status

                    if not npu_status().get("has_llm"):
                        return
                    desc = str(npu_describe_image(image_b64, prompt=prompt) or "").strip()
                if desc:
                    with self._lock:
                        self._ambient_scene_note = desc[:220]
                        self._ambient_scene_at = time.time()
                        self._ambient_npu_calls += 1
            except Exception:
                pass
            finally:
                with self._lock:
                    self._ambient_npu_busy = False

        threading.Thread(target=_run, daemon=True, name="halolive-ambient-npu").start()

    def prompt_context(self, *, max_age_s: float = 45.0) -> str:
        """Return a compact, non-intrusive presence context line for 35B system_hint."""
        now = time.time()
        with self._lock:
            fresh_frame = self._last_observed_at > 0.0 and (now - self._last_observed_at) <= max_age_s
            fresh_note = bool(self._ambient_scene_note) and (now - self._ambient_scene_at) <= 90.0
            if not fresh_frame and not fresh_note:
                return ""
            bits: list[str] = []
            if fresh_frame:
                if self._user_present:
                    bits.append("caller present")
                    if self._looking_at_avatar:
                        bits.append("looking at you")
                    if self._smile_score >= 0.35:
                        bits.append("smiling")
                    if self._head_gesture in ("nod", "shake") and (now - self._head_gesture_at) <= 4.0:
                        bits.append(f"just gave a head {self._head_gesture}")
                else:
                    bits.append("caller stepped away from camera")
            if fresh_note:
                bits.append(f"ambient scene: {self._ambient_scene_note}")
            if not bits:
                return ""
            return "[Live visual presence: " + "; ".join(bits) + "]"

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "detector": self._detector_kind,
                "landmarker_available": self._landmarker_path.is_file(),
                "user_present": self._user_present,
                "looking_at_avatar": self._looking_at_avatar,
                "smile_score": self._smile_score,
                "head_yaw_deg": self._head_yaw_deg,
                "head_pitch_deg": self._head_pitch_deg,
                "head_gesture": self._head_gesture,
                "scene_delta": self._scene_delta,
                "frames_processed": self._frames_processed,
                "last_frame_ms": self._last_frame_ms,
                "ambient_scene_note": self._ambient_scene_note,
                "ambient_scene_age_s": (
                    round(max(0.0, time.time() - self._ambient_scene_at), 1)
                    if self._ambient_scene_at > 0.0
                    else None
                ),
                "ambient_npu_calls": self._ambient_npu_calls,
            }


_TRACKER_LOCK = threading.Lock()
_TRACKER: VisualPresenceTracker | None = None


def get_presence_tracker() -> VisualPresenceTracker:
    global _TRACKER
    with _TRACKER_LOCK:
        if _TRACKER is None:
            _TRACKER = VisualPresenceTracker()
        return _TRACKER
