# SPDX-License-Identifier: Apache-2.0
"""Isolated subprocess worker for local ROCm portrait generation (ZImagePipeline / FluxPipeline)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated local portrait generator.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir).expanduser().resolve()
    idx_file = model_dir / "model_index.json"
    if not idx_file.is_file():
        print(json.dumps({"ok": False, "error": f"model_index.json not found in {model_dir}"}), flush=True)
        return 2

    idx = json.loads(idx_file.read_text(encoding="utf-8"))
    cls_name = str(idx.get("_class_name") or "").strip()

    import diffusers
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    t0 = time.perf_counter()

    if cls_name == "ZImagePipeline":
        steps = max(4, min(int(args.steps or 8), 12))
        pipe = diffusers.ZImagePipeline.from_pretrained(str(model_dir), torch_dtype=dtype)
        pipe = pipe.to(device)
        gen = torch.Generator(device=device).manual_seed(int(args.seed))
        result = pipe(
            prompt=args.prompt,
            width=int(args.width),
            height=int(args.height),
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=gen,
        )
    elif cls_name == "FluxPipeline":
        steps = max(2, min(int(args.steps or 4), 8))
        pipe = diffusers.FluxPipeline.from_pretrained(str(model_dir), torch_dtype=dtype)
        pipe = pipe.to(device)
        gen = torch.Generator(device=device).manual_seed(int(args.seed))
        result = pipe(
            prompt=args.prompt,
            width=int(args.width),
            height=int(args.height),
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=gen,
        )
    else:
        print(json.dumps({"ok": False, "error": f"Unsupported pipeline class: {cls_name!r}"}), flush=True)
        return 3

    img = result.images[0]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    dt_s = round(time.perf_counter() - t0, 2)
    print(
        json.dumps(
            {
                "ok": True,
                "pipeline": cls_name,
                "model": model_dir.name,
                "steps": steps,
                "seed": int(args.seed),
                "width": int(args.width),
                "height": int(args.height),
                "elapsed_s": dt_s,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
