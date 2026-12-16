#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate VoiceDesign candidate WAVs with Qwen3-TTS-12Hz-1.7B-VoiceDesign."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

DEFAULT_TEXT = (
    "Good afternoon, Ian. I am Halo, warm, sharp, and ready to dive into whatever "
    "we are building today. Tell me what is on your mind."
)

CANDIDATES: list[tuple[str, str]] = [
    (
        "banderas_velvet",
        "A warm, deep, smooth, charismatic Spanish-accented baritone male voice in his "
        "late 40s, velvet studio closeness, relaxed unhurried cadence, subtle playful "
        "warmth, crisp English diction.",
    ),
    (
        "banderas_deep",
        "A rich, resonant, slightly gravelly Andalusian Spanish-accented baritone male "
        "voice in his early 50s, confident cinematic presence, unhurried conversational "
        "delivery, close warm microphone.",
    ),
    (
        "banderas_crisp",
        "A charming, articulate, lively Spanish-inflected baritone male voice in his "
        "40s, friendly warmth and smooth timbre, natural conversational rhythm, clear "
        "studio audio.",
    ),
]


def _ensure_tf457_on_path(repo_root: Path) -> None:
    tf457 = repo_root / "tf457"
    if tf457.is_dir() and str(tf457) not in sys.path:
        sys.path.insert(0, str(tf457))


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    _ensure_tf457_on_path(repo_root)

    parser = argparse.ArgumentParser(description="Audition Spanish-baritone voices via Qwen3-TTS VoiceDesign.")
    parser.add_argument(
        "--model-dir",
        default=str(repo_root / "weights" / "qwen3-tts" / "Qwen3-TTS-12Hz-1.7B-VoiceDesign"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(repo_root / "weights" / "qwen3-tts" / "auditions"),
    )
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(
        os.path.expanduser(args.model_dir),
        device_map=args.device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    print(f"loaded VoiceDesign in {time.perf_counter() - t_load:.2f}s", flush=True)

    for idx, (name, instruct) in enumerate(CANDIDATES):
        torch.manual_seed(args.seed + idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + idx)
        t0 = time.perf_counter()
        wavs, sr = model.generate_voice_design(
            text=args.text,
            instruct=instruct,
            language="English",
        )
        elapsed = time.perf_counter() - t0
        arr = np.asarray(wavs[0], dtype=np.float32)
        dur = len(arr) / float(sr)
        wav_path = out_dir / f"{name}.wav"
        txt_path = out_dir / f"{name}.txt"
        sf.write(str(wav_path), arr, sr, subtype="PCM_16")
        txt_path.write_text(args.text + "\n", encoding="utf-8")
        print(
            f"[{idx + 1}] {wav_path.name}: {dur:.2f}s audio in {elapsed:.2f}s "
            f"(RTF {elapsed / max(dur, 1e-6):.2f}x, sr={sr})",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
