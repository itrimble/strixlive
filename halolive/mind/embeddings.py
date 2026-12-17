# SPDX-License-Identifier: Apache-2.0
"""Local CPU semantic text embeddings for StrixLive persistent & episodic memory.

Hardware research on AMD Strix Halo (Ryzen AI Max+ 395 / gfx1151):
- Primary: Google DeepMind ``EmbeddingGemma 2`` (``/home/ian/models/extras/embeddinggemma-2``,
  Apache 2.0, 270M text backbone, 768-dim, ~35 ms/query on CPU bfloat16, 0% GPU contention).
- Fallback: ``Qwen3-Embedding-0.6B`` (``.../Qwen3-Embedding-0.6B``, 1024-dim, ~80 ms/query).
- Final fallback: disabled (FTS5 BM25 + recency only) when ``HALOLIVE_EMBED_MODEL=off`` or
  no local weights directory is present.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

_DEFAULT_GEMMA2_DIRS = (
    "/home/ian/models/extras/embeddinggemma-2",
    "~/models/extras/embeddinggemma-2",
    "~/halolive-0.2/weights/embeddinggemma-2",
)
_DEFAULT_QWEN3_DIRS = (
    "/home/ian/models/media/ACE-Step-Ace-Step1.5/Qwen3-Embedding-0.6B",
    "~/models/media/ACE-Step-Ace-Step1.5/Qwen3-Embedding-0.6B",
    "~/halolive-0.2/weights/qwen3-embedding-0.6b",
)


def _first_existing_dir(candidates: tuple[str, ...]) -> Path | None:
    for raw in candidates:
        p = Path(raw).expanduser()
        if p.is_dir() and (p / "config.json").is_file():
            return p
    return None


def resolve_embed_spec() -> tuple[str, str, Path | None]:
    """Return ``(model_id, kind, model_dir)`` from env + local disk."""
    raw = os.environ.get("HALOLIVE_EMBED_MODEL", "auto").strip()
    low = raw.lower()
    if low in ("0", "off", "none", "false", "disabled"):
        return ("disabled", "disabled", None)

    if low not in ("", "auto"):
        p = Path(raw).expanduser()
        if p.is_dir() and (p / "config.json").is_file():
            kind = "qwen3" if "qwen" in p.name.lower() else "embeddinggemma2"
            return (p.name, kind, p)
        if "gemma" in low:
            found = _first_existing_dir(_DEFAULT_GEMMA2_DIRS)
            if found is not None:
                return ("embeddinggemma-2", "embeddinggemma2", found)
        if "qwen" in low:
            found = _first_existing_dir(_DEFAULT_QWEN3_DIRS)
            if found is not None:
                return ("Qwen3-Embedding-0.6B", "qwen3", found)
        return ("disabled", "disabled", None)

    gemma_dir = _first_existing_dir(_DEFAULT_GEMMA2_DIRS)
    if gemma_dir is not None:
        return ("embeddinggemma-2", "embeddinggemma2", gemma_dir)
    qwen_dir = _first_existing_dir(_DEFAULT_QWEN3_DIRS)
    if qwen_dir is not None:
        return ("Qwen3-Embedding-0.6B", "qwen3", qwen_dir)
    return ("disabled", "disabled", None)


class LocalEmbedder:
    """Thread-safe lazy text encoder running cleanly without blocking ROCm inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded_key: str = ""
        self._tok: Any = None
        self._model: Any = None
        self._kind: str = "disabled"
        self._model_id: str = "disabled"
        self._dim: int = 0
        self._device: str = os.environ.get("HALOLIVE_EMBED_DEVICE", "cpu").strip() or "cpu"
        self._load_error: str = ""

    def _ensure_loaded(self) -> bool:
        model_id, kind, model_dir = resolve_embed_spec()
        if kind == "disabled" or model_dir is None:
            return False
        want_key = f"{model_dir}:{self._device}"
        with self._lock:
            if self._model is not None and self._loaded_key == want_key:
                return True
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                dtype = torch.bfloat16 if self._device == "cpu" or torch.cuda.is_available() else torch.float32
                tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
                mdl = AutoModel.from_pretrained(
                    str(model_dir),
                    local_files_only=True,
                    dtype=dtype,
                )
                mdl.eval()
                if self._device != "cpu" and torch.cuda.is_available():
                    mdl = mdl.to(self._device)
                hidden_size = int(getattr(mdl.config, "hidden_size", 0) or 0)
                if not hidden_size and hasattr(mdl.config, "text_config"):
                    hidden_size = int(getattr(mdl.config.text_config, "hidden_size", 0) or 0)
                self._tok = tok
                self._model = mdl
                self._kind = kind
                self._model_id = model_id
                self._dim = hidden_size or (768 if kind == "embeddinggemma2" else 1024)
                self._loaded_key = want_key
                self._load_error = ""
                return True
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                self._model = None
                self._tok = None
                return False

    def active_model_name(self) -> str:
        model_id, kind, _ = resolve_embed_spec()
        if kind == "disabled":
            return "fts5-only"
        return self._model_id if self._model is not None else model_id

    def status(self) -> dict[str, Any]:
        model_id, kind, model_dir = resolve_embed_spec()
        loaded = self._model is not None
        dim = self._dim or (768 if kind == "embeddinggemma2" else (1024 if kind == "qwen3" else 0))
        return {
            "enabled": kind != "disabled",
            "loaded": loaded,
            "model": self._model_id if loaded else model_id,
            "kind": kind,
            "dim": dim,
            "device": self._device,
            "path": str(model_dir) if model_dir is not None else None,
            "error": self._load_error or None,
        }

    def encode_texts(self, texts: list[str], *, is_query: bool = False) -> np.ndarray | None:
        clean = [str(t or "").strip() for t in texts if str(t or "").strip()]
        if not clean:
            return None
        if not self._ensure_loaded():
            return None
        import torch

        with self._lock:
            tok = self._tok
            mdl = self._model
            kind = self._kind
            if tok is None or mdl is None:
                return None

            if kind == "qwen3" and is_query:
                formatted = [
                    f"Instruct: Retrieve relevant personal memories and past conversations\nQuery:{t}"
                    for t in clean
                ]
            elif kind == "embeddinggemma2":
                prefix = "task: search result | query: " if is_query else "title: none | text: "
                formatted = [prefix + t for t in clean]
            else:
                formatted = clean

            batch = tok(
                formatted,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            if self._device != "cpu" and torch.cuda.is_available():
                batch = {k: v.to(self._device) for k, v in batch.items()}

            with torch.inference_mode():
                out = mdl(**batch)
                hidden = out.last_hidden_state.float()
                mask = batch["attention_mask"].unsqueeze(-1).float()
                if kind == "qwen3":
                    idx = batch["attention_mask"].sum(dim=1) - 1
                    idx = idx.clamp(min=0)
                    emb = hidden[torch.arange(hidden.size(0), device=hidden.device), idx]
                else:
                    emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
                vec = emb.detach().cpu().numpy().astype(np.float32)
            if self._dim == 0 and vec.ndim == 2:
                self._dim = int(vec.shape[1])
            return vec

    def encode_query(self, query: str) -> np.ndarray | None:
        mat = self.encode_texts([query], is_query=True)
        if mat is None or mat.shape[0] == 0:
            return None
        return mat[0]

    def encode_document(self, text: str) -> np.ndarray | None:
        mat = self.encode_texts([text], is_query=False)
        if mat is None or mat.shape[0] == 0:
            return None
        return mat[0]


_EMBEDDER = LocalEmbedder()


def get_embedder() -> LocalEmbedder:
    return _EMBEDDER


def vec_to_blob(vec: np.ndarray | None) -> bytes | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    return arr.tobytes()


def blob_to_vec(blob: bytes | memoryview | None) -> np.ndarray | None:
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.size == 0:
        return None
    return arr


def cosine_sim(query_vec: np.ndarray | None, doc_vec: np.ndarray | None) -> float:
    if query_vec is None or doc_vec is None:
        return 0.0
    if query_vec.shape != doc_vec.shape or query_vec.size == 0:
        return 0.0
    # Vectors are L2 normalized on encode; clamp dot product into [0, 1] for hybrid scoring.
    val = float(np.dot(query_vec, doc_vec))
    return max(0.0, min(1.0, val))


def calibrated_similarity(
    query_vec: np.ndarray | None,
    doc_vec: np.ndarray | None,
    kind: str = "",
) -> float:
    """Map raw cosine similarity onto a noise-floored [0, 1] relevance score.

    Empirically measured on strix1:
    - EmbeddingGemma 2 unrelated baseline is ~0.54-0.60, relevant >= 0.72.
    - Qwen3-Embedding-0.6B unrelated baseline is ~0.07-0.19, relevant >= 0.40.
    """
    raw = cosine_sim(query_vec, doc_vec)
    floor = 0.67 if "gemma" in (kind or "").lower() else 0.36
    if raw <= floor:
        return 0.0
    return max(0.0, min(1.0, (raw - floor) / max(1e-6, 1.0 - floor)))
