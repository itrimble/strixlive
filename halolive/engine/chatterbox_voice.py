# SPDX-License-Identifier: Apache-2.0
"""Chatterbox Turbo (350M) voice synthesis with cached speaker conditionals & token-chunk streaming."""

from __future__ import annotations

import contextlib
import io
import os
import threading
import time
from typing import Any, Callable, Iterator

import numpy as np

from halolive.engine.interface import BackendNotReady
from halolive.engine.qwen3_voice import trim_speech_silence
from halolive.engine.tts import (
    clean_for_tts,
    default_chatterbox_dir,
    default_voice_ref_path,
    resample_24k_to_44k_16k,
)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"model": None, "ref_key": None}
_STREAM_STATS: dict[str, Any] = {
    "last_ttfa_ms": None,
    "last_total_ms": None,
    "last_chunks": 0,
    "streaming_calls": 0,
}

_MOOD_SAMPLING: dict[str, tuple[float, float]] = {
    "warm": (0.78, 0.95),
    "curious": (0.85, 0.95),
    "playful": (0.90, 0.95),
    "excited": (0.92, 0.96),
    "soft": (0.68, 0.92),
    "thoughtful": (0.72, 0.93),
}

_S3GEN_SIL = 4299
_RAMP_CHUNK_TOKENS = 14
_S3GEN_MAX_TOKEN = 6561
_SAMPLES_PER_TOKEN_24K = 960  # 24000 Hz / 25 Hz speech tokens


def chatterbox_stream_stats() -> dict[str, Any]:
    with _LOCK:
        return dict(_STREAM_STATS)


def _load_model() -> Any:
    with _LOCK:
        model = _CACHE["model"]
        ref_path = default_voice_ref_path()
        ref_key: tuple[str, float] | None = None
        if ref_path.is_file():
            ref_key = (str(ref_path), ref_path.stat().st_mtime)

        if model is None:
            try:
                import torch
                from chatterbox.tts_turbo import ChatterboxTurboTTS
            except ImportError as exc:
                raise BackendNotReady(
                    "chatterbox-tts is not installed in this Python environment."
                ) from exc

            if not torch.cuda.is_available():
                raise BackendNotReady(
                    "Chatterbox Turbo requires a visible ROCm/CUDA GPU."
                )

            ckpt_dir = default_chatterbox_dir()
            if (ckpt_dir / "t3_turbo_v1.safetensors").is_file():
                model = ChatterboxTurboTTS.from_local(str(ckpt_dir), "cuda")
            else:
                model = ChatterboxTurboTTS.from_pretrained("cuda")

            # pyloudnorm returns float64, which fails float32 mel_filter matmul on ROCm.
            orig_norm = model.norm_loudness
            model.norm_loudness = (
                lambda wav, sr, target_lufs=-27: np.asarray(
                    orig_norm(wav, sr, target_lufs), dtype=np.float32
                )
            )
            _CACHE["model"] = model
            _CACHE["ref_key"] = None

        if ref_key is not None and _CACHE["ref_key"] != ref_key:
            model.prepare_conditionals(str(ref_path), exaggeration=0.0, norm_loudness=True)
            _CACHE["ref_key"] = ref_key
        elif ref_key is None and model.conds is None:
            raise BackendNotReady(
                f"Chatterbox Turbo reference audio not found: {ref_path}"
            )
        return model


def chunk_token_target(chunks_emitted: int, *, first_n: int, next_n: int) -> int:
    """Speech tokens to collect before emitting the next piece.

    Pieces two and three stay small: only one 400 ms block is playing at that point, and a
    full-size piece would not be ready before it runs out.
    """
    if chunks_emitted == 0:
        return first_n
    return min(next_n, _RAMP_CHUNK_TOKENS) if chunks_emitted <= 2 else next_n


def _crossfade_join(prev_tail: np.ndarray | None, wav: np.ndarray, fade_samples: int) -> np.ndarray:
    """Cosine-crossfade the leading ``fade_samples`` of ``wav`` against ``prev_tail``."""
    if prev_tail is None or prev_tail.size == 0 or wav.size == 0:
        return wav
    n = min(int(fade_samples), int(prev_tail.size), int(wav.size))
    if n <= 1:
        return wav
    t = np.linspace(0.0, np.pi, n, dtype=np.float32)
    w_in = 0.5 * (1.0 - np.cos(t))
    w_out = 1.0 - w_in
    out = wav.copy()
    out[:n] = prev_tail[-n:] * w_out + wav[:n] * w_in
    return out


def synthesize_pcm(text: str, *, mood: str = "warm") -> tuple[bytes, np.ndarray]:
    """Synthesize cleaned speech via Chatterbox Turbo -> (44.1 kHz s16le, 16 kHz f32)."""
    cleaned = clean_for_tts(text, backend="chatterbox")
    if not cleaned:
        return b"", np.zeros(0, dtype=np.float32)

    import torch

    temp, top_p = _MOOD_SAMPLING.get(mood, _MOOD_SAMPLING["warm"])
    model = _load_model()

    with _LOCK, torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        wav_t = model.generate(
            cleaned,
            temperature=temp,
            top_p=top_p,
            repetition_penalty=1.2,
        )
    wav_np = wav_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
    if os.environ.get("HALOLIVE_TTS_TRIM_SILENCE", "1").strip() != "0":
        wav_np = trim_speech_silence(wav_np, sr=24000)
    return resample_24k_to_44k_16k(wav_np)


def synthesize_pcm_stream(
    text: str,
    *,
    mood: str = "warm",
    first_chunk_tokens: int | None = None,
    chunk_tokens: int | None = None,
    left_context_tokens: int = 6,
    lookahead_tokens: int = 2,
    crossfade_ms: float = 18.0,
    max_gen_len: int = 1000,
    should_stop: Callable[[], bool] | None = None,
) -> Iterator[tuple[bytes, np.ndarray]]:
    """Stream Chatterbox Turbo speech tokens into incremental 2-step S3Gen audio chunks.

    Yields ``(pcm_44k_s16le, pcm_16k_f32)`` chunks as soon as the first ~14-18 speech
    tokens (~0.6-0.7s audio) are ready, slashing first-audio latency from ~2.1s down to
    ~400-650 ms while preserving exact Amanda voice cloning quality and instant barge-in.
    """
    cleaned = clean_for_tts(text, backend="chatterbox")
    if not cleaned:
        return

    import torch
    import torch.nn.functional as F
    from chatterbox.tts_turbo import punc_norm
    from transformers.generation.logits_process import (
        LogitsProcessorList,
        RepetitionPenaltyLogitsProcessor,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    first_n = max(
        8,
        int(
            first_chunk_tokens
            if first_chunk_tokens is not None
            else os.environ.get("HALOLIVE_CB_FIRST_CHUNK_TOKENS", "16")
        ),
    )
    next_n = max(
        12,
        int(
            chunk_tokens
            if chunk_tokens is not None
            else os.environ.get("HALOLIVE_CB_CHUNK_TOKENS", "28")
        ),
    )
    apply_wm = os.environ.get("HALOLIVE_CHATTERBOX_WATERMARK", "0").strip() == "1"
    trim_edge = os.environ.get("HALOLIVE_TTS_TRIM_SILENCE", "1").strip() != "0"
    fade_samples = max(0, int(round(crossfade_ms * 24000.0 / 1000.0)))

    temp, top_p = _MOOD_SAMPLING.get(mood, _MOOD_SAMPLING["warm"])
    model = _load_model()
    t3 = model.t3
    device = model.device

    norm_text = punc_norm(cleaned)
    text_tokens = model.tokenizer(norm_text, return_tensors="pt", padding=True, truncation=True).input_ids.to(device)

    logits_processors = LogitsProcessorList()
    if temp > 0 and temp != 1.0:
        logits_processors.append(TemperatureLogitsWarper(temp))
    logits_processors.append(TopKLogitsWarper(1000))
    if top_p < 1.0:
        logits_processors.append(TopPLogitsWarper(top_p))
    logits_processors.append(RepetitionPenaltyLogitsProcessor(1.2))

    t_start = time.perf_counter()
    first_ttfa_ms: float | None = None
    chunks_emitted = 0

    def _decode_window(
        all_valid: list[int],
        emit_start: int,
        emit_end: int,
        *,
        is_first: bool,
        is_final: bool,
        prev_tail: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        ctx_start = max(0, emit_start - left_context_tokens)
        win_end = len(all_valid) if is_final else min(len(all_valid), emit_end + lookahead_tokens)
        window = list(all_valid[ctx_start:win_end])
        sil_pad = 3 if is_final else 0
        if sil_pad:
            window.extend([_S3GEN_SIL] * sil_pad)
        if not window:
            return np.zeros(0, dtype=np.float32), prev_tail

        tok_t = torch.tensor(window, dtype=torch.long, device=device)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            wav_t, _ = model.s3gen.inference(
                speech_tokens=tok_t,
                ref_dict=model.conds.gen,
                n_cfm_timesteps=2,
            )
        wav = wav_t.squeeze(0).detach().float().cpu().numpy()
        if apply_wm and getattr(model, "watermarker", None) is not None:
            wav = np.asarray(model.watermarker.apply_watermark(wav, sample_rate=model.sr), dtype=np.float32)

        total_win_tokens = len(window)
        spt = wav.size / float(max(1, total_win_tokens))
        left_drop = int(round((emit_start - ctx_start) * spt))
        if is_final:
            right_keep = wav.size
        else:
            right_keep = int(round((emit_end - ctx_start) * spt))
        left_drop = max(0, min(wav.size, left_drop))
        right_keep = max(left_drop, min(wav.size, right_keep))

        # Keep a tiny fade tail for seamless cosine crossfade into the next chunk.
        next_tail: np.ndarray | None = None
        if not is_final and fade_samples > 0 and right_keep + fade_samples <= wav.size:
            next_tail = wav[right_keep : right_keep + fade_samples].copy()

        seg = wav[left_drop:right_keep].copy()
        if prev_tail is not None and fade_samples > 0 and seg.size > 0:
            seg = _crossfade_join(prev_tail, seg, fade_samples)

        if trim_edge and seg.size > 0:
            if is_first and is_final:
                seg = trim_speech_silence(seg, sr=24000)
            elif is_first:
                # Keep trailing boundary intact for chunk 1 crossfade.
                trimmed = trim_speech_silence(seg, sr=24000, pre_roll_ms=25.0, post_roll_ms=5000.0)
                if trimmed.size >= int(0.08 * 24000):
                    seg = trimmed
            elif is_final:
                trimmed = trim_speech_silence(seg, sr=24000, pre_roll_ms=5000.0, post_roll_ms=50.0)
                if trimmed.size >= int(0.06 * 24000):
                    seg = trimmed
        return seg, next_tail

    valid_tokens: list[int] = []
    emitted_until = 0
    prev_tail: np.ndarray | None = None
    stopped_early = False
    locked_gain: float | None = None

    def _compute_utterance_gain(seg: np.ndarray) -> float:
        active = seg[np.abs(seg) > 0.008]
        if active.size < 480:
            return 1.0
        rms = float(np.sqrt(np.mean(active * active) + 1e-12))
        target_rms = 10.0 ** (-20.0 / 20.0)
        return max(0.5, min(2.0, target_rms / max(rms, 1e-6)))

    # Preallocated history buffer avoids O(N^2) torch.cat inside T3 decoding loop.
    hist_buf = torch.empty((1, max_gen_len + 2), dtype=torch.long, device=device)
    hist_len = 0

    with _LOCK, torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        try:
            speech_start_token = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
            embeds, _ = t3.prepare_input_embeds(
                t3_cond=model.conds.t3,
                text_tokens=text_tokens,
                speech_tokens=speech_start_token,
                cfg_weight=0.0,
            )
            llm_outputs = t3.tfmr(inputs_embeds=embeds, use_cache=True)
            hidden_states = llm_outputs[0]
            past_key_values = llm_outputs.past_key_values

            speech_logits = t3.speech_head(hidden_states[:, -1:])
            processed_logits = logits_processors(speech_start_token, speech_logits[:, -1, :])
            probs = F.softmax(processed_logits.float(), dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)

            tok_id = int(next_tok.item())
            hist_buf[0, 0] = tok_id
            hist_len = 1
            if tok_id != int(t3.hp.stop_speech_token) and tok_id < _S3GEN_MAX_TOKEN:
                valid_tokens.append(tok_id)
            current_tok = next_tok

            for _step in range(max_gen_len):
                if should_stop is not None and should_stop():
                    stopped_early = True
                    break
                if tok_id == int(t3.hp.stop_speech_token):
                    break

                cur_embed = t3.speech_emb(current_tok)
                llm_outputs = t3.tfmr(
                    inputs_embeds=cur_embed,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                hidden_states = llm_outputs[0]
                past_key_values = llm_outputs.past_key_values
                speech_logits = t3.speech_head(hidden_states)

                processed_logits = logits_processors(hist_buf[:, :hist_len], speech_logits[:, -1, :])
                if torch.all(processed_logits == -float("inf")):
                    break
                probs = F.softmax(processed_logits.float(), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                tok_id = int(next_tok.item())
                if hist_len < hist_buf.shape[1]:
                    hist_buf[0, hist_len] = tok_id
                    hist_len += 1
                current_tok = next_tok
                if tok_id == int(t3.hp.stop_speech_token):
                    break
                if tok_id < _S3GEN_MAX_TOKEN:
                    valid_tokens.append(tok_id)

                target = chunk_token_target(chunks_emitted, first_n=first_n, next_n=next_n)
                if (len(valid_tokens) - emitted_until) >= (target + lookahead_tokens):
                    emit_end = emitted_until + target
                    seg, prev_tail = _decode_window(
                        valid_tokens,
                        emitted_until,
                        emit_end,
                        is_first=(chunks_emitted == 0),
                        is_final=False,
                        prev_tail=prev_tail,
                    )
                    emitted_until = emit_end
                    if seg.size > 0:
                        if locked_gain is None:
                            locked_gain = _compute_utterance_gain(seg)
                        pcm44, pcm16 = resample_24k_to_44k_16k(seg, fixed_gain=locked_gain)
                        if pcm44:
                            if first_ttfa_ms is None:
                                first_ttfa_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                            chunks_emitted += 1
                            yield pcm44, pcm16

            if not stopped_early and len(valid_tokens) > emitted_until:
                seg, _ = _decode_window(
                    valid_tokens,
                    emitted_until,
                    len(valid_tokens),
                    is_first=(chunks_emitted == 0),
                    is_final=True,
                    prev_tail=prev_tail,
                )
                if seg.size > 0:
                    if locked_gain is None:
                        locked_gain = _compute_utterance_gain(seg)
                    pcm44, pcm16 = resample_24k_to_44k_16k(seg, fixed_gain=locked_gain)
                    if pcm44:
                        if first_ttfa_ms is None:
                            first_ttfa_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                        chunks_emitted += 1
                        yield pcm44, pcm16
        finally:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            _STREAM_STATS["last_ttfa_ms"] = first_ttfa_ms
            _STREAM_STATS["last_total_ms"] = total_ms
            _STREAM_STATS["last_chunks"] = chunks_emitted
            _STREAM_STATS["streaming_calls"] = int(_STREAM_STATS.get("streaming_calls") or 0) + 1
