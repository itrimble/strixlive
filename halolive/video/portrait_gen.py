# SPDX-License-Identifier: Apache-2.0
"""Subprocess manager for on-demand local portrait synthesis (`ZImagePipeline` / `FluxPipeline`).

Keeps zero diffusion weights pinned inside the main live engine process: spawns
``_portrait_gen_worker.py``, renders a single portrait PNG, returns bytes, and exits
so unified memory returns immediately to 0 GB extra allocation.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from halolive.engine.interface import BackendNotReady, EngineError

_LOCK = threading.Lock()


def default_image_gen_dir() -> Path:
    """Resolve the local diffusers portrait model directory on Strix Halo."""
    raw = os.environ.get("HALOLIVE_IMAGE_GEN_MODEL", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    for cand in (
        Path.home() / "models" / "extras" / "z-image-turbo",
        Path.home() / "models" / "extras" / "flux1-schnell",
    ):
        if (cand / "model_index.json").is_file():
            return cand
    return Path.home() / "models" / "extras" / "z-image-turbo"


def portrait_gen_available() -> bool:
    """Return True when local portrait synthesis is enabled and model files exist."""
    if os.environ.get("HALOLIVE_IMAGE_GEN", "1").strip() == "0":
        return False
    return (default_image_gen_dir() / "model_index.json").is_file()


def _parse_size(size: str) -> tuple[int, int]:
    parts = str(size or "768x768").lower().replace("×", "x").split("x")
    if len(parts) != 2:
        return 768, 768
    try:
        w = int(parts[0].strip())
        h = int(parts[1].strip())
    except ValueError:
        return 768, 768
    w = max(512, min(1024, (w // 16) * 16))
    h = max(512, min(1024, (h // 16) * 16))
    return w, h


def generate_portrait_png(
    prompt: str,
    *,
    size: str = "768x768",
    steps: int | None = None,
    seed: int = 0,
    timeout_s: float = 180.0,
) -> tuple[bytes, dict[str, Any]]:
    """Render one studio portrait PNG inside an isolated subprocess."""
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        raise EngineError("prompt is required")
    if not portrait_gen_available():
        raise BackendNotReady(
            f"Local portrait generator is unavailable (expected {default_image_gen_dir()})."
        )

    model_dir = default_image_gen_dir()
    width, height = _parse_size(size)
    eff_seed = int(seed) if int(seed or 0) > 0 else random.SystemRandom().randint(1, 2_147_483_646)
    worker_py = Path(__file__).resolve().with_name("_portrait_gen_worker.py")

    with _LOCK:
        with tempfile.TemporaryDirectory(prefix="halolive-pgen-") as td:
            out_png = Path(td) / "portrait.png"
            cmd = [
                sys.executable,
                str(worker_py),
                "--model-dir",
                str(model_dir),
                "--prompt",
                clean_prompt,
                "--width",
                str(width),
                "--height",
                str(height),
                "--seed",
                str(eff_seed),
                "--out",
                str(out_png),
            ]
            if steps is not None and int(steps) > 0:
                cmd.extend(["--steps", str(int(steps))])
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise EngineError(f"Portrait generation timed out after {timeout_s}s") from exc

            meta: dict[str, Any] = {}
            for line in reversed((proc.stdout or "").splitlines()):
                s = line.strip()
                if s.startswith("{"):
                    try:
                        parsed = json.loads(s)
                        if isinstance(parsed, dict):
                            meta = parsed
                            break
                    except json.JSONDecodeError:
                        pass

            if proc.returncode != 0 or not out_png.is_file():
                err_msg = meta.get("error") or (proc.stderr or proc.stdout or "").strip()[-400:]
                raise EngineError(f"Portrait generation failed: {err_msg or f'exit {proc.returncode}'}")

            png_bytes = out_png.read_bytes()
            if not png_bytes:
                raise EngineError("Portrait generator produced empty file")
            meta.setdefault("model", model_dir.name)
            meta.setdefault("seed", eff_seed)
            return png_bytes, meta
