# SPDX-License-Identifier: Apache-2.0
"""Kyutai Moshika/Moshi 7B full-duplex speech-to-speech brain for ROCm.

Runs Mimi (24 kHz neural audio codec, 80 ms / 1920-sample frames) paired with
Moshi LMGen in persistent streaming contexts. Emits 24 kHz mono float32 agent
audio plus streamed text tokens directly from 24 kHz user mic frames.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

import numpy as np

MOSHI_SAMPLE_RATE = 24000
MOSHI_FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz (12.5 Hz codec rate)
DEFAULT_MOSHI_REPO = "kyutai/moshika-pytorch-bf16"


class MoshiBrain:
    """Streaming full-duplex Moshi 7B session returning 80 ms audio+text steps."""

    def __init__(
        self,
        repo: str = DEFAULT_MOSHI_REPO,
        *,
        device: str = "cuda",
        quant: str = "none",
        compile_lm: bool = False,
        temp: float = 0.8,
        temp_text: float = 0.7,
    ) -> None:
        import torch
        from moshi.models.lm import LMGen
        from moshi.models.loaders import CheckpointInfo

        self._torch = torch
        self.repo = repo
        self.device = torch.device(device)
        self.quant = (quant or "none").strip().lower()
        self.compile_lm = bool(compile_lm)

        t0 = time.monotonic()
        info = CheckpointInfo.from_hf_repo(repo)
        self.mimi = info.get_mimi(device=self.device)
        self.mimi.eval()
        self.lm = info.get_moshi(device=self.device, dtype=torch.bfloat16)
        self.lm.eval()
        self.tokenizer = info.get_text_tokenizer()

        if self.quant == "int8":
            from torchao.quantization import Int8WeightOnlyConfig, quantize_

            quantize_(self.lm, Int8WeightOnlyConfig())
        elif self.quant != "none":
            raise ValueError(f"unsupported quant {quant!r}; expected none or int8")

        if self.compile_lm:
            self.lm = torch.compile(self.lm, mode="default")

        self.lm_gen = LMGen(
            self.lm,
            use_sampling=True,
            temp=temp,
            temp_text=temp_text,
        )
        self._stack: contextlib.ExitStack | None = None
        self.load_s = round(time.monotonic() - t0, 3)
        self.amd_verified = False
        self._open_streams()

    def _open_streams(self) -> None:
        self.close()
        stack = contextlib.ExitStack()
        stack.enter_context(self.mimi.streaming(1))
        stack.enter_context(self.lm_gen.streaming(1))
        self._stack = stack

    def reset(self) -> None:
        """Reset Mimi and LMGen streaming caches for a new turn or barge-in."""
        self._open_streams()

    def close(self) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    def warmup(self, steps: int = 4) -> float:
        t0 = time.monotonic()
        silence = np.zeros(MOSHI_FRAME_SAMPLES, dtype=np.float32)
        for _ in range(steps):
            self.step_frame_24k(silence, sync_timing=True)
        self.reset()
        return round(time.monotonic() - t0, 3)

    def step_frame_24k(
        self, user_pcm_24k_1920: np.ndarray, *, sync_timing: bool = False
    ) -> tuple[np.ndarray, str, float]:
        """Advance one 80 ms 24 kHz frame; returns (agent_pcm_24k, text_piece, step_ms)."""
        torch = self._torch
        arr = np.asarray(user_pcm_24k_1920, dtype=np.float32).reshape(-1)
        if arr.size < MOSHI_FRAME_SAMPLES:
            arr = np.pad(arr, (0, MOSHI_FRAME_SAMPLES - arr.size))
        elif arr.size > MOSHI_FRAME_SAMPLES:
            arr = arr[:MOSHI_FRAME_SAMPLES]

        if sync_timing and self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.monotonic()

        out_pieces: list[np.ndarray] = []
        text_parts: list[str] = []
        with torch.no_grad():
            chunk = torch.from_numpy(np.ascontiguousarray(arr)).to(
                device=self.device, dtype=torch.float32
            ).view(1, 1, MOSHI_FRAME_SAMPLES)
            codes = self.mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = self.lm_gen.step(codes[:, :, c : c + 1])
                if tokens is None:
                    continue
                pcm = self.mimi.decode(tokens[:, 1:])
                out_pieces.append(pcm[0, 0].detach().float().cpu().numpy())
                tok_id = int(tokens[0, 0, 0].item())
                if tok_id not in (0, 3):
                    piece = self.tokenizer.id_to_piece(tok_id).replace("\u2581", " ")
                    text_parts.append(piece)

        if sync_timing and self.device.type == "cuda":
            torch.cuda.synchronize()
        step_ms = (time.monotonic() - t0) * 1000.0
        agent_pcm = (
            np.concatenate(out_pieces).astype(np.float32, copy=False)
            if out_pieces
            else np.zeros(MOSHI_FRAME_SAMPLES, dtype=np.float32)
        )
        return agent_pcm, "".join(text_parts), step_ms

    def info(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "quant": self.quant,
            "compile_lm": self.compile_lm,
            "sample_rate": MOSHI_SAMPLE_RATE,
            "frame_samples": MOSHI_FRAME_SAMPLES,
            "frame_ms": 80,
            "load_s": self.load_s,
            "amd_verified": False,
        }
