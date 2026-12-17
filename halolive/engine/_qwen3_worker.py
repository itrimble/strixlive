#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Persistent tf457 subprocess worker for Qwen3-TTS-12Hz-0.6B-Base."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path


def _prepend_tf457() -> None:
    tf457 = Path(__file__).resolve().parents[2] / "tf457"
    if tf457.is_dir() and str(tf457) not in sys.path:
        sys.path.insert(0, str(tf457))


def main(argv: list[str] | None = None) -> int:
    _prepend_tf457()
    parser = argparse.ArgumentParser(description="Persistent Qwen3-TTS stdio worker.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--ref-wav", required=True)
    parser.add_argument("--ref-txt", default="")
    parser.add_argument("--xvec", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    proto_out = sys.stdout
    # Keep JSON protocol on proto_out while routing third-party banners/warnings to stderr.
    sys.stdout = sys.stderr

    def _emit(payload: dict[str, object]) -> None:
        proto_out.write(json.dumps(payload) + "\n")
        proto_out.flush()

    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        os.path.expanduser(args.model_dir),
        device_map=args.device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    use_xvec = bool(args.xvec or not args.ref_txt.strip())
    prompt = model.create_voice_clone_prompt(
        ref_audio=os.path.expanduser(args.ref_wav),
        ref_text=args.ref_txt.strip() or None,
        x_vector_only_mode=use_xvec,
    )
    _emit({"ready": True})

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            _emit({"ok": False, "error": str(exc)})
            continue

        text = str(req.get("text") or "").strip()
        if not text:
            _emit({"ok": False, "error": "empty text"})
            continue

        try:
            gen_kwargs: dict[str, object] = {
                "text": text,
                "language": "English",
                "voice_clone_prompt": prompt,
                "max_new_tokens": min(1024, max(96, len(text) * 6)),
            }
            with torch.inference_mode():
                try:
                    wavs, sr = model.generate_voice_clone(**gen_kwargs)
                except TypeError:
                    gen_kwargs.pop("max_new_tokens", None)
                    wavs, sr = model.generate_voice_clone(**gen_kwargs)
            arr = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            b64 = base64.b64encode(arr.tobytes()).decode("ascii")
            _emit({"ok": True, "sr": int(sr), "n": int(arr.size), "f32_b64": b64})
        except Exception as exc:
            _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
