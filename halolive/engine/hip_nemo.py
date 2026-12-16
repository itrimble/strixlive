# SPDX-License-Identifier: Apache-2.0
"""Parakeet TDT on ROCm via NeMo 3.0.0.

NeMo's TDT loader calls ``check_cuda_python_cuda_graphs_conditional_nodes_supported``,
which calls ``cuda.bindings`` ``cuDriverGetVersion``. On HIP that raises
``DynamicLibNotFoundError`` (it looks for the NVIDIA driver library). NeMo only
catches ``ImportError``, ``ModuleNotFoundError``, and ``EnvironmentError``, so
``from_pretrained`` dies before any audio is read.

On a HIP build this module replaces that probe with an ``ImportError`` before
NeMo imports it, which is the path NeMo already uses to select
``CudaGraphsMode.NO_WHILE_LOOPS``. It then sets ``use_cuda_graph_decoder`` false
through ``change_decoding_strategy``. Both steps were what made
``nvidia/parakeet-tdt-0.6b-v3`` transcribe on strix1 on 2026-12-13, in a script
outside this repository. This module itself has not been executed on AMD.
"""

from __future__ import annotations

import time
from typing import Any

from halolive.engine.audio import PARAKEET_RATE, at_rate, wav_to_mono_float
from halolive.engine.interface import BackendNotReady

PARAKEET_REPO = "nvidia/parakeet-tdt-0.6b-v3"
NEMO_VERSION = "3.0.0"
_MODEL: Any = None
_PATCHED = False


def driver_probe_as_import_error(exc: BaseException) -> ImportError:
    return ImportError(
        "HIP has no NVIDIA libcuda; CUDA-graph while loops are disabled "
        f"({type(exc).__name__}: {exc})"
    )


def install_hip_cuda_graph_guard() -> None:
    """Patch NeMo's probe before any decoder module imports the original function."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        import nemo.core.utils.cuda_python_utils as cuda_utils
    except ImportError as exc:
        raise BackendNotReady(
            "NeMo is not installed. On the Strix box, install the rocm extra: "
            "nemo_toolkit[asr]==3.0.0. See STRIX_TEST.md."
        ) from exc
    original = cuda_utils.check_cuda_python_cuda_graphs_conditional_nodes_supported

    def guarded() -> None:
        try:
            original()
        except (ImportError, ModuleNotFoundError, OSError):
            raise
        except Exception as exc:
            raise driver_probe_as_import_error(exc) from exc

    cuda_utils.check_cuda_python_cuda_graphs_conditional_nodes_supported = guarded
    _PATCHED = True


def disable_cuda_graphs(model: Any) -> None:
    """Turn the graph decoder off. Direct attribute writes get rebuilt by NeMo."""
    from omegaconf import open_dict

    decoding = model.cfg.decoding
    with open_dict(decoding):
        decoding.use_cuda_graph_decoder = False
        greedy = decoding.greedy if "greedy" in decoding else None
        if greedy is not None:
            greedy.use_cuda_graph_decoder = False
        beam = decoding.beam if "beam" in decoding else None
        if beam is not None:
            beam.allow_cuda_graphs = False
    model.change_decoding_strategy(decoding)


def load_parakeet() -> Any:
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    try:
        import torch
    except ImportError as exc:
        raise BackendNotReady("PyTorch is not installed") from exc
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        raise BackendNotReady(
            "Parakeet on the rocm backend needs a HIP build of PyTorch and a visible GPU. "
            "This process does not have one."
        )
    install_hip_cuda_graph_guard()
    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.from_pretrained(PARAKEET_REPO)
    disable_cuda_graphs(model)
    model = model.to("cuda")
    model.eval()
    _MODEL = model
    return model


def transcribe_wav(wav: bytes) -> dict[str, Any]:
    samples, rate = wav_to_mono_float(wav)
    audio = at_rate(samples, rate, PARAKEET_RATE)
    model = load_parakeet()
    import torch

    tensor = torch.tensor(audio, dtype=torch.float32)
    started = time.perf_counter()
    outputs = model.transcribe([tensor], batch_size=1, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    text = _hypothesis_text(outputs[0] if outputs else "")
    return {
        "text": text,
        "backend": "rocm",
        "model": PARAKEET_REPO,
        "nemo": NEMO_VERSION,
        "dtype": "fp32",
        "device": "cuda",
        "cuda_graphs": False,
        "seconds": round(elapsed, 4),
        "audio_seconds": round(len(audio) / PARAKEET_RATE, 4),
        "lip_sync": False,
        "amd_verified": False,
        "note": (
            "NeMo 3.0.0 with CUDA graphs forced off for HIP. "
            "An independent script on strix1 (2026-12-13) measured this checkpoint; "
            "this function has not been timed on AMD."
        ),
    }


def _hypothesis_text(item: Any) -> str:
    text = getattr(item, "text", None)
    if text is None and isinstance(item, str):
        text = item
    return str(text or "").strip()
