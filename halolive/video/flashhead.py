# SPDX-License-Identifier: Apache-2.0
"""Named SoulX-FlashHead checkpoint for a bf16 ROCm load.

The weights live in ``Soul-AILab/SoulX-FlashHead-1_3B`` (Hugging Face model
card fetched 2026-12-13, repo sha 74d81686a7bd750b276ec1ade295bc4077c5868a).

This loader uses the **Pro** variant plus the Wan 2.1 VAE:

- DiT: ``Model_Pro/diffusion_pytorch_model.safetensors``, 6.03 GB on the file page.
  Apache-2.0.
- VAE: ``VAE_Wan/Wan2.1_VAE.pth``, 508 MB on the file page. Apache-2.0.
- Audio encoder: ``facebook/wav2vec2-base-960h`` ``model.safetensors``.
  Apache-2.0. The card lists 94,395,552 fp32 parameters (about 360 MB for that
  file). The full wav2vec repo ``usedStorage`` is about 2.33 GB because it also
  ships TensorFlow and pickle copies. Download the safetensors file.

The model card says the Lite variant's LTX-Video 0.9 VAE is OpenRAIL-M and must
not be relicensed. Lite is not the default here. ``VAE_LTX`` is 1.68 GB and is
not downloaded by ``allow_patterns`` below.

The whole FlashHead repo ``usedStorage`` is about 19.0 GB because it contains
Lite, Pro, both VAEs, and sample videos. The named Pro files are about 6.9 GB
plus the wav2vec safetensors.

No FlashHead forward has been run on gfx1151. ``amd_verified`` stays false.
"""

from __future__ import annotations

import os
from typing import Any

FLASHHEAD_REPO = "Soul-AILab/SoulX-FlashHead-1_3B"
FLASHHEAD_VARIANT = "pro"
WAV2VEC_REPO = "facebook/wav2vec2-base-960h"
DIT_FILE = "Model_Pro/diffusion_pytorch_model.safetensors"
VAE_FILE = "VAE_Wan/Wan2.1_VAE.pth"
WAV2VEC_FILE = "model.safetensors"
ALLOW_PATTERNS = (
    "Model_Pro/*",
    "VAE_Wan/*",
    "config.json",
    "model_index.json",
    "README.md",
)

FLASHHEAD_SPEC: dict[str, Any] = {
    "repo": FLASHHEAD_REPO,
    "variant": FLASHHEAD_VARIANT,
    "dit": DIT_FILE,
    "vae": VAE_FILE,
    "wav2vec_repo": WAV2VEC_REPO,
    "wav2vec_file": WAV2VEC_FILE,
    "dtype": "bf16",
    "attention": "sdpa",
    "lossy_accel": False,
    "license": {
        "dit": "Apache-2.0",
        "vae_wan": "Apache-2.0",
        "vae_ltx": "OpenRAIL-M (not downloaded)",
        "wav2vec2": "Apache-2.0",
    },
    "download": {
        "dit": "6.03 GB (Hugging Face file page, 2026-12-13)",
        "vae": "508 MB (Hugging Face file page, 2026-12-13)",
        "wav2vec_safetensors": "about 360 MB (94,395,552 fp32 parameters)",
        "named_files": "about 6.9 GB, not the 19 GB full repository",
    },
    "frames_requested": 24,
    "fps": 25,
    "gate_ms": 960,
    "amd_verified": False,
    "measured_on_amd": False,
    "note": (
        "Official Pro stream slices are described in SoulX-FlashHead generate_video.py "
        "as 28 new frames. This benchmark asks for 24 and records how many frames "
        "the pipeline actually returns. A missing time is not a pass."
    ),
}


def checkpoint_spec() -> dict[str, Any]:
    return dict(FLASHHEAD_SPEC)


def download_checkpoint(dest: str) -> str:
    """Download the Pro files and wav2vec safetensors. Does not load them."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required to download FlashHead") from exc
    snapshot_download(
        FLASHHEAD_REPO,
        local_dir=os.path.join(dest, "SoulX-FlashHead-1_3B"),
        allow_patterns=list(ALLOW_PATTERNS),
    )
    snapshot_download(
        WAV2VEC_REPO,
        local_dir=os.path.join(dest, "wav2vec2-base-960h"),
        allow_patterns=[
            "model.safetensors",
            "config.json",
            "preprocessor_config.json",
            "feature_extractor_config.json",
            "vocab.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ],
    )
    return dest


def load_dit_bf16(path: str, device: str = "cuda") -> dict[str, Any]:
    """Load the Pro DiT safetensors as bf16 on ``device``. This is a weight load, not a sample."""
    import torch
    from safetensors.torch import load_file

    tensors = load_file(path, device=device)
    cast = {key: value.to(dtype=torch.bfloat16) for key, value in tensors.items()}
    n_params = sum(tensor.numel() for tensor in cast.values())
    return {"tensors": cast, "params": n_params, "dtype": "bf16", "amd_verified": False}
