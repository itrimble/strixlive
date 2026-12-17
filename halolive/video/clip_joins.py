# SPDX-License-Identifier: Apache-2.0
"""Optical-flow join, onset carry-over, and speech-to-idle flow transitions on 512x512 RGB24 frames."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from halolive.engine.interface import FRAME_BYTES, FRAME_H, FRAME_W


@lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    xy = np.indices((FRAME_H, FRAME_W), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    xy.setflags(write=False)
    return xy


def _pixels(item: bytes) -> np.ndarray:
    return np.frombuffer(item, np.uint8).reshape(FRAME_H, FRAME_W, 3)


def _gray(item: bytes) -> np.ndarray:
    import cv2

    return cv2.cvtColor(_pixels(item), cv2.COLOR_RGB2GRAY)


def _center_luma_diff(a_bytes: bytes, b_bytes: bytes) -> float:
    import cv2

    delta = cv2.absdiff(_gray(a_bytes)[90:324, 138:370], _gray(b_bytes)[90:324, 138:370])
    return float(delta.mean())


def inset_joins(
    frames: list[bytes],
    previous: bytes,
    following: bytes,
    *,
    count: int = 9,
    max_distance: float = 20.0,
) -> list[bytes]:
    """Keep frame count and interior unchanged. Return an empty list on mismatched poses."""
    if count < 1 or len(frames) <= count * 2:
        return []
    if any(len(item) != FRAME_BYTES for item in (previous, following, *frames)):
        return []
    import cv2

    ends = [(previous, 0, 1), (following, -1, -1)]
    todo = []
    for anchor, edge, step in ends:
        # Calibrated on centered 512 px Amanda frames. Do not stretch between distant poses.
        distance = _center_luma_diff(anchor, frames[edge])
        if distance > max_distance:
            return []
        if distance > 2.0:
            todo.append((anchor, edge, step))
    if not todo:
        return list(frames)

    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    engine.setFinestScale(0)
    grid = _grid()
    result = list(frames)

    def reduced(item: bytes) -> np.ndarray:
        return cv2.resize(_gray(item), (128, 128), interpolation=cv2.INTER_AREA)

    def warp(item: bytes, delta: np.ndarray) -> np.ndarray:
        return cv2.remap(
            _pixels(item), grid + delta, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101
        )

    for anchor, edge, step in todo:
        start = reduced(anchor)
        for j in range(count):
            idx = edge + step * j
            t = (j + 1) / (count + 1)
            alpha = t * t * (3.0 - 2.0 * t)
            target = reduced(frames[idx])
            # Average forward and reverse flow. Convert from quarter size to full pixels.
            flow = (engine.calc(start, target, None) - engine.calc(target, start, None)) * 2
            flow = cv2.GaussianBlur(np.clip(flow, -24, 24), (3, 3), 0.6)
            motion = cv2.resize(flow, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)
            a = warp(anchor, -alpha * motion)
            b = warp(frames[idx], (1.0 - alpha) * motion)
            result[idx] = cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0).tobytes()
    return result


def inset_entry_join(frames: list[bytes], previous: bytes, *, count: int = 4) -> list[bytes]:
    """Smoothly bridge speech onset frames[:count] from ``previous`` without double-face ghosting."""
    if count < 1 or len(frames) < count or len(previous) != FRAME_BYTES:
        return list(frames)
    if any(len(item) != FRAME_BYTES for item in frames[:count]):
        return list(frames)
    try:
        import cv2
    except Exception:
        return list(frames)

    try:
        distance = _center_luma_diff(previous, frames[0])
        if distance <= 2.0 or distance > 22.0:
            return list(frames)
        engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        engine.setFinestScale(0)
        grid = _grid()
        result = list(frames)
        start = cv2.resize(_gray(previous), (128, 128), interpolation=cv2.INTER_AREA)
        prev_px = _pixels(previous)
        for j in range(count):
            t = (j + 1) / (count + 1)
            alpha = t * t * (3.0 - 2.0 * t)
            target_px = _pixels(frames[j])
            target = cv2.resize(_gray(frames[j]), (128, 128), interpolation=cv2.INTER_AREA)
            flow = (engine.calc(start, target, None) - engine.calc(target, start, None)) * 2
            flow = cv2.GaussianBlur(np.clip(flow, -24, 24), (3, 3), 0.6)
            motion = cv2.resize(flow, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)
            a = cv2.remap(prev_px, grid - alpha * motion, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            b = cv2.remap(target_px, grid + (1.0 - alpha) * motion, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            result[j] = cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0).tobytes()
        return result
    except Exception:
        return list(frames)


def flow_bridge(src_bytes: bytes, dst_bytes: bytes, n_frames: int = 10) -> list[bytes]:
    """Generate an optical-flow morphed transition from ``src_bytes`` to ``dst_bytes``.

    Falls back to smoothstep pixel cross-fade if OpenCV DIS is unavailable or poses match/diverge too far.
    """
    if n_frames <= 0 or len(src_bytes) != FRAME_BYTES or len(dst_bytes) != FRAME_BYTES:
        return []
    try:
        import cv2

        distance = _center_luma_diff(src_bytes, dst_bytes)
        if 1.5 < distance <= 32.0:
            engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            engine.setFinestScale(0)
            grid = _grid()
            src_px = _pixels(src_bytes)
            dst_px = _pixels(dst_bytes)
            g_src = cv2.resize(_gray(src_bytes), (128, 128), interpolation=cv2.INTER_AREA)
            g_dst = cv2.resize(_gray(dst_bytes), (128, 128), interpolation=cv2.INTER_AREA)
            flow = (engine.calc(g_src, g_dst, None) - engine.calc(g_dst, g_src, None)) * 2
            flow = cv2.GaussianBlur(np.clip(flow, -24, 24), (3, 3), 0.6)
            motion = cv2.resize(flow, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)
            out: list[bytes] = []
            for i in range(n_frames):
                t = (i + 1) / float(n_frames + 1)
                alpha = t * t * (3.0 - 2.0 * t)
                a = cv2.remap(src_px, grid - alpha * motion, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
                b = cv2.remap(dst_px, grid + (1.0 - alpha) * motion, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
                out.append(cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0).tobytes())
            return out
    except Exception:
        pass

    src_f = np.frombuffer(src_bytes, dtype=np.uint8).astype(np.float32)
    dst_f = np.frombuffer(dst_bytes, dtype=np.uint8).astype(np.float32)
    out_fb: list[bytes] = []
    for i in range(n_frames):
        t = (i + 1) / float(n_frames + 1)
        alpha = t * t * (3.0 - 2.0 * t)
        frame = np.clip(src_f * (1.0 - alpha) + dst_f * alpha, 0.0, 255.0).round().astype(np.uint8)
        out_fb.append(frame.tobytes())
    return out_fb
