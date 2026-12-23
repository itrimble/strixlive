# SPDX-License-Identifier: Apache-2.0
"""AvatarForcing talking-head runner for AMD Strix Halo (PyTorch ROCm).

Uses TaekyungKi/AvatarForcing (CVPR 2026) via the streaming-optimized fork
``johnrobinsn/AvatarForcing`` (real-valued cos/sin RoPE, 2-branch CFG when
``u_cfg_scale=0``) with optional pure-PyTorch fast-path decoder rewrites from
``halolive.video.decoder_fast``.

Weights live outside the repository (default ``~/halolive-0.2/weights/avatarforcing``):
- ``flow_transformer.pth`` (~614 MB)
- ``motion_autoencoder.pth`` (~181 MB)
- ``wav2vec2-base-960h/`` (~360 MB safetensors)

Upstream weights are CC BY-NC 4.0 (non-commercial).
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

AVATARFORCING_REPO = "https://github.com/TaekyungKi/AvatarForcing"
AVATARFORCING_FORK = "https://github.com/johnrobinsn/AvatarForcing"
AVATARFORCING_WEIGHTS_MIRROR = "multimodalart/AvatarForcingHelpers"
WAV2VEC_REPO = "facebook/wav2vec2-base-960h"

DEFAULT_FPS = 25
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_BLOCK_FRAMES = 10
DEFAULT_PRIMER_FRAMES = 50
DEFAULT_IMAGE_SIZE = 512
REANCHOR_POS_LIMIT = 960  # flow_transformer max_seq_len=1024; reanchor safely before overflow

AVATARFORCING_SPEC: dict[str, Any] = {
    "repo": AVATARFORCING_REPO,
    "fork": AVATARFORCING_FORK,
    "weights_mirror": AVATARFORCING_WEIGHTS_MIRROR,
    "flow_ckpt": "flow_transformer.pth",
    "mae_ckpt": "motion_autoencoder.pth",
    "wav2vec_repo": WAV2VEC_REPO,
    "flow_dtype": "fp32",
    "decoder_dtype": "fp16",
    "block_frames": DEFAULT_BLOCK_FRAMES,
    "primer_frames": DEFAULT_PRIMER_FRAMES,
    "fps": DEFAULT_FPS,
    "block_ms": 400,
    "resolution": DEFAULT_IMAGE_SIZE,
    "license": "CC BY-NC 4.0",
    "amd_verified": False,
    "measured_on_amd": False,
}


def default_src_dir() -> str:
    return os.path.expanduser(os.environ.get("HALOLIVE_AVATARFORCING_SRC", "~/AvatarForcing"))


def default_weights_dir() -> str:
    return os.path.expanduser(
        os.environ.get("HALOLIVE_AVATARFORCING_WEIGHTS", "~/halolive-0.2/weights/avatarforcing")
    )


def shaped_pink_noise(
    n_samples: int,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    level_dbfs: float = -50.0,
    seed: int = 42,
) -> np.ndarray:
    """Return 1/f pink noise at ``level_dbfs`` RMS (mono float32).

    Used as an in-distribution idle room-tone floor for wav2vec2 instead of
    zeros, which sit outside wav2vec2's training distribution and trigger faint
    mouth motion during silence.
    """
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    spec *= 1.0 / np.sqrt(np.maximum(freqs, 1.0))
    pink = np.fft.irfft(spec, n=n_samples).astype(np.float32)
    rms = float(np.sqrt(np.mean(pink * pink)))
    target_rms = 10.0 ** (level_dbfs / 20.0)
    pink *= target_rms / (rms + 1e-12)
    return pink


def _center_crop_resize_rgb(image_rgb: np.ndarray, size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    if h != w:
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        image_rgb = image_rgb[y0 : y0 + side, x0 : x0 + side]
    if image_rgb.shape[0] != size or image_rgb.shape[1] != size:
        try:
            import cv2

            interp = cv2.INTER_AREA if image_rgb.shape[0] > size else cv2.INTER_CUBIC
            image_rgb = cv2.resize(image_rgb, (size, size), interpolation=interp)
        except ImportError:
            from PIL import Image

            image_rgb = np.asarray(
                Image.fromarray(image_rgb).resize((size, size), Image.Resampling.BICUBIC)
            )
    return np.ascontiguousarray(image_rgb, dtype=np.uint8)


def load_portrait_tensor(image_path: str, *, size: int = DEFAULT_IMAGE_SIZE, device: str = "cpu"):
    """Load an RGB portrait as ``[1, 3, H, W]`` float32 normalized to ``[-1, 1]``."""
    import torch

    path = os.path.expanduser(image_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"avatar portrait not found: {path}")
    try:
        import cv2

        bgr = cv2.imread(path)
        if bgr is None:
            raise ValueError(f"cv2.imread failed for {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        from PIL import Image

        rgb = np.asarray(Image.open(path).convert("RGB"))

    rgb = _center_crop_resize_rgb(rgb, size=size)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor.to(device=device, dtype=torch.float32)


def pixels_to_rgb24(pixels: Any) -> np.ndarray:
    """Convert model output ``[1, k, 3, H, W]`` or ``[k, 3, H, W]`` in [-1, 1] to uint8 HWC."""
    import torch

    if pixels.ndim == 5:
        pixels = pixels.squeeze(0)
    # Match upstream AvatarForcing fixed [-1, 1] scale or per-chunk min/max:
    # AvatarForcing's MAE outputs in [-1, 1]; clamp(-1, 1) * 0.5 + 0.5 preserves
    # consistent brightness across streaming chunks (avoids frame-to-frame flicker).
    vid = pixels.detach().float().clamp(-1.0, 1.0)
    vid = ((vid + 1.0) * 127.5).round().clamp(0.0, 255.0).to(torch.uint8)
    return vid.permute(0, 2, 3, 1).contiguous().cpu().numpy()


@dataclass
class BlockStats:
    block_idx: int
    frames: int
    flow_s: float
    kv_s: float
    decode_s: float
    total_s: float
    fps: float
    realtime_factor: float
    peak_alloc_gb: float
    reanchored: bool = False


def detect_closure_frames(
    pcm_16k: np.ndarray,
    *,
    fps: int = 25,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Detect silent pauses (1.0) and pre-plosive stop closures (0.75) per 40 ms video frame."""
    arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    if arr.size == 0 or fps <= 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float32)

    spf = max(1, int(round(sample_rate / float(fps))))
    n_frames = max(1, math.ceil(arr.size / float(spf)))
    padded_len = n_frames * spf
    if arr.size < padded_len:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[: arr.size] = arr
    else:
        padded = arr[:padded_len]

    frames = padded.reshape(n_frames, spf)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=1) + 1e-12)
    active = rms[rms > 1e-4]
    if active.size == 0:
        return np.zeros(n_frames, dtype=np.float32)
    ref_rms = float(np.percentile(active, 95))
    if ref_rms < 1e-4:
        return np.zeros(n_frames, dtype=np.float32)

    rel_db = 20.0 * np.log10(np.maximum(rms, 1e-8) / ref_rms)
    weights = np.zeros(n_frames, dtype=np.float32)
    weights[rel_db < -38.0] = 1.0

    for t in range(max(0, n_frames - 1)):
        next_peak = float(rel_db[t + 1]) if t + 2 >= n_frames else float(max(rel_db[t + 1], rel_db[t + 2]))
        if rel_db[t] < -22.0 and (next_peak - float(rel_db[t])) >= 10.0:
            if weights[t] < 0.75:
                weights[t] = 0.75
    return weights


class AvatarForcingRunner:
    """Stateful streaming runner for AvatarForcing on PyTorch (ROCm or CUDA)."""

    def __init__(
        self,
        *,
        src_dir: str | None = None,
        weights_dir: str | None = None,
        device: str = "cuda:0",
        nfe: int = 10,
        a_cfg_scale: float = 2.0,
        u_cfg_scale: float = 1.5,
        sharpen: float = 0.0,
        closure_boost: float = 0.65,
        audio_shift_frames: int = 0,
        flow_dtype: str = "fp32",
        decoder_dtype: str = "fp16",
        fast_decoder: bool = True,
        compile_flow: str | None = None,
        compile_decoder: str | None = None,
        seed: int = 25,
    ) -> None:
        import torch
        from omegaconf import OmegaConf

        self.src_dir = os.path.expanduser(src_dir or default_src_dir())
        self.weights_dir = os.path.expanduser(weights_dir or default_weights_dir())
        self.device = device
        self.nfe = int(nfe)
        self.a_cfg_scale = float(a_cfg_scale)
        self.u_cfg_scale = max(0.0, float(u_cfg_scale))
        self.sharpen = max(0.0, float(sharpen))
        self.closure_boost = max(0.0, min(1.0, float(closure_boost)))
        self.audio_shift_frames = int(audio_shift_frames)
        self.flow_dtype_name = flow_dtype
        self.decoder_dtype_name = decoder_dtype
        self.fast_decoder = bool(fast_decoder)
        self.compile_flow = compile_flow
        self.compile_decoder = compile_decoder
        self.seed = int(seed)

        if self.src_dir not in sys.path:
            sys.path.insert(0, self.src_dir)

        cfg_path = os.path.join(self.src_dir, "configs", "inference.yaml")
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"AvatarForcing config missing: {cfg_path}")

        opt = OmegaConf.load(cfg_path)
        opt.rank = device
        opt.mixed_precision = False
        opt.wav2vec_model_path = os.path.join(self.weights_dir, "wav2vec2-base-960h")

        if self.fast_decoder:
            from models.avatarforcing import styledecoder as sd_mod
            from halolive.video.decoder_fast import patch_styledecoder

            patch_styledecoder(sd_mod)

        from models.avatarforcing.AvatarForcing import AvatarForcing

        self.opt = opt
        self.model = AvatarForcing(opt).to(device)
        w2v = getattr(getattr(self.model, "audio_encoder", None), "wav2vec2", None)
        if w2v is not None:
            if hasattr(w2v, "set_attn_implementation"):
                w2v.set_attn_implementation("eager")
            elif getattr(w2v, "config", None) is not None:
                w2v.config._attn_implementation = "eager"
            # transformers 5.x Wav2Vec2Encoder.forward no longer populates hidden_states
            # unless wrapped by @capture_outputs; capture layer outputs cleanly if absent.
            orig_encoder_fwd = w2v.encoder.forward

            def _encoder_fwd_with_hidden(
                hidden_states,
                attention_mask=None,
                output_attentions=None,
                output_hidden_states=None,
                return_dict=None,
            ):
                from transformers.modeling_outputs import BaseModelOutput

                captured: list[Any] = []
                handles = [
                    layer.register_forward_hook(
                        lambda _m, _i, o: captured.append(o[0] if isinstance(o, tuple) else o)
                    )
                    for layer in w2v.encoder.layers
                ]
                try:
                    res = orig_encoder_fwd(hidden_states, attention_mask=attention_mask)
                finally:
                    for h in handles:
                        h.remove()
                if getattr(res, "hidden_states", None) is not None:
                    return res
                return BaseModelOutput(
                    last_hidden_state=res.last_hidden_state,
                    hidden_states=(hidden_states, *captured),
                    attentions=None,
                )

            w2v.encoder.forward = _encoder_fwd_with_hidden
        self._load_ckpt(os.path.join(self.weights_dir, "motion_autoencoder.pth"))
        self._load_ckpt(os.path.join(self.weights_dir, "flow_transformer.pth"))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.fps = int(opt.fps)
        self.sample_rate = int(opt.sampling_rate)
        self.samples_per_frame = int(self.sample_rate / self.fps)
        self.primer_frames = int(self.model.num_frames_for_clip)
        self.block_frames = int(opt.num_frames_per_block)
        self.dim_w = int(opt.dim_w)
        self.dim_m = int(opt.dim_m)

        # Configure precision: flow_transformer stays fp32 by default (diffusion
        # sampling amplifies bf16/fp16 rounding); MAE decoder can run in pure fp16.
        self.flow_autocast_dtype = torch.bfloat16 if flow_dtype == "bf16" else None
        self.dec_dtype = torch.float16 if decoder_dtype == "fp16" else torch.float32
        if self.dec_dtype == torch.float16:
            self.model.motion_autoencoder.dec.half()
            # Direction.forward calls torch.linalg.qr which requires float32.
            self.model.motion_autoencoder.dec.direction.float()

        if self.compile_flow or self.compile_decoder:
            import torch._dynamo as _dynamo

            _dynamo.config.cache_size_limit = 8
            _dynamo.config.accumulated_cache_size_limit = 8

        if self.compile_flow:
            self.model.flow_transformer.forward_with_precomputed = torch.compile(
                self.model.flow_transformer.forward_with_precomputed,
                mode=self.compile_flow,
                dynamic=False,
                fullgraph=False,
            )
        if self.compile_decoder:
            self.model.motion_autoencoder.dec = torch.compile(
                self.model.motion_autoencoder.dec,
                mode=self.compile_decoder,
                dynamic=False,
                fullgraph=False,
            )

        self.denoising_step_list = torch.tensor(
            np.linspace(opt.num_train_timestep, 0, self.nfe - 1).tolist(),
            dtype=torch.float32,
        )
        # Step with timestep==0 is a no-op in solve_closed (hist_mask is True).
        self._active_steps = [
            (i, t) for i, t in enumerate(self.denoising_step_list) if float(t.item()) > 0.0
        ]
        self.model.denoising_step_list = self.denoising_step_list

        # Reference state
        self._s_r: Any = None
        self._r_s: Any = None
        self._s_r_feats_expanded: list[Any] | None = None
        self._s_r_unsq: Any = None

        # Streaming state
        self._rng = torch.Generator(device=device)
        self._rng.manual_seed(self.seed)
        self._prev_tail: Any = None
        self._pos: int = 0
        self._last_wa_tail: Any = None
        self._last_user_wa_tail: Any = None
        self._last_user_motion_tail: Any = None

        # Precompute 5 s of pink-noise silence features for idle frames.
        self.silence_feats = self._precompute_silence_feats(seconds=5)

    def _load_ckpt(self, path: str) -> None:
        import torch

        if not os.path.isfile(path):
            raise FileNotFoundError(f"checkpoint not found: {path}")
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in state_dict:
                    param.copy_(state_dict[name].to(device=self.device, dtype=param.dtype))

    def _precompute_silence_feats(self, seconds: int = 5):
        import torch

        pcm = shaped_pink_noise(seconds * self.sample_rate, sample_rate=self.sample_rate)
        n_frames = seconds * self.fps
        with torch.inference_mode():
            t = torch.from_numpy(pcm).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            feats = self.model.audio_encoder.inference(t, seq_len=n_frames)
        return feats.float().detach()  # [1, 125, 512] on device

    def set_reference(self, image_path: str) -> None:
        import torch

        avatar_ref = load_portrait_tensor(image_path, size=DEFAULT_IMAGE_SIZE, device=self.device)
        with torch.inference_mode():
            s_r, r_s_lambda, s_r_feats = self.model.encode_image_into_latent(avatar_ref)
            r_s = self.model.motion_autoencoder.dec.direction(r_s_lambda.float())
        self._s_r = s_r.to(dtype=self.dec_dtype)
        self._r_s = r_s.float()
        self._s_r_unsq = self._s_r.unsqueeze(1)
        self._s_r_feats_expanded = [
            f.to(dtype=self.dec_dtype).repeat_interleave(self.block_frames, dim=0)
            for f in s_r_feats
        ]

    def encode_audio_16k(self, pcm_16k: np.ndarray) -> Any:
        """Encode mono 16 kHz float32 audio into ``[1, T, 512]`` wav2vec features at 25 fps."""
        import torch

        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return torch.zeros((1, 0, self.dim_w), device=self.device, dtype=torch.float32)
        n_frames = max(1, math.ceil(arr.size * self.fps / self.sample_rate))
        # Normalize on active speech rather than trailing padding so short turns preserve contrast.
        active = arr[np.abs(arr) > 1e-4]
        stat = active if active.size >= 1600 else arr
        mean = float(stat.mean())
        std = float(np.sqrt(np.mean((stat - mean) ** 2) + 1e-7))
        normed = ((arr - mean) / std).astype(np.float32)
        with torch.inference_mode():
            t = torch.from_numpy(normed).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            feats = self.model.audio_encoder.inference(t, seq_len=n_frames)
        feats = feats.float()
        cboost = float(getattr(self, "closure_boost", 0.0))
        if cboost > 0.0 and getattr(self, "silence_feats", None) is not None and feats.shape[1] > 0:
            w = detect_closure_frames(arr, fps=self.fps, sample_rate=self.sample_rate)
            t_len = int(feats.shape[1])
            if w.size < t_len:
                w_fit = np.zeros(t_len, dtype=np.float32)
                w_fit[: w.size] = w
            else:
                w_fit = w[:t_len]
            alpha_np = np.clip(w_fit * cboost, 0.0, 1.0).astype(np.float32)
            if np.any(alpha_np > 0.0):
                sil, _ = self.silence_slice(0, t_len)
                alpha = torch.from_numpy(alpha_np).to(device=feats.device, dtype=feats.dtype).view(1, t_len, 1)
                feats = feats * (1.0 - alpha) + sil.to(device=feats.device, dtype=feats.dtype) * alpha
        return feats

    def silence_slice(self, phase: int, length: int) -> tuple[Any, int]:
        """Return ``[1, length, 512]`` pink-noise features wrapping around cached 5 s loop."""
        import torch

        total = self.silence_feats.shape[1]
        out = []
        rem = length
        cur = phase % total
        while rem > 0:
            take = min(rem, total - cur)
            out.append(self.silence_feats[:, cur : cur + take, :])
            cur = (cur + take) % total
            rem -= take
        return torch.cat(out, dim=1), cur

    def encode_user_frame_motion(
        self, frame_rgb: np.ndarray, *, repeat_frames: int = DEFAULT_BLOCK_FRAMES
    ) -> Any:
        """Encode a single RGB24 user camera frame into ``[1, repeat_frames, dim_w]`` motion latents."""
        import torch

        rgb = _center_crop_resize_rgb(np.asarray(frame_rgb, dtype=np.uint8), size=DEFAULT_IMAGE_SIZE)
        arr = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous().to(
            device=self.device, dtype=torch.float32
        )
        with torch.inference_mode():
            m_lambda = self.model.motion_autoencoder.enc.enc_motion(t)
            m_dir = self.model.motion_autoencoder.dec.direction(m_lambda.float())
        m_dir = m_dir.float().reshape(1, 1, -1)
        if repeat_frames > 1:
            m_dir = m_dir.expand(1, int(repeat_frames), -1).contiguous()
        return m_dir

    def _prepare_reactive_cfg_condition(
        self,
        wa: Any,
        wa_user: Any,
        motion_user: Any,
        wr: Any,
        *,
        seq_len: int,
        context_len: int = 2,
    ) -> tuple[Any, Any, Any]:
        """2-branch CFG [uncond(nulls), cond(avatar_pink, user_wa, user_motion)] keeping batch=2 speed."""
        import torch

        B = int(wa.shape[0])
        null_wa = torch.zeros_like(wa)
        null_user_wa = torch.zeros_like(wa_user)
        null_user_motion = torch.zeros_like(motion_user)

        wa_cat = torch.cat([null_wa, wa], dim=0)
        wa_user_cat = torch.cat([null_user_wa, wa_user], dim=0)
        motion_user_cat = torch.cat([null_user_motion, motion_user], dim=0)
        wr_cat = torch.cat([wr, wr], dim=0)

        precomputed_c = self.model.flow_transformer.compute_condition(
            wa=wa_cat, wa_user=wa_user_cat, motion_user=motion_user_cat, train=False
        )
        precomputed_wr = self.model.flow_transformer.compute_wr_embedded(
            wr=wr_cat, seq_len=seq_len + context_len, train=False
        )
        timestep_list = [t.item() for t in self.denoising_step_list]
        precomputed_adaLN = self.model.flow_transformer.precompute_timestep_adaLN(
            timestep_list=timestep_list, batch_size=2 * B
        )
        return precomputed_c, precomputed_wr, precomputed_adaLN

    def _run_denoise_steps(
        self,
        x_t: Any,
        *,
        precomputed_c: Any,
        precomputed_wr: Any,
        precomputed_adaLN: Any,
        start_pos: int,
        use_kv_cache: bool,
        cfg_scale: float | None = None,
    ):
        import torch

        B = 1
        eff_cfg = self.a_cfg_scale if cfg_scale is None else float(cfg_scale)
        ctx = (
            torch.autocast(device_type="cuda", dtype=self.flow_autocast_dtype)
            if self.flow_autocast_dtype is not None
            else torch.autocast(device_type="cuda", enabled=False)
        )
        with ctx:
            for index, current_timestep in self._active_steps:
                x_t = self.model.solve_cfg(
                    B=B,
                    index=index,
                    current_timestep=current_timestep,
                    x_t=x_t,
                    precomputed_c=precomputed_c,
                    precomputed_wr=precomputed_wr,
                    precomputed_adaLN=precomputed_adaLN,
                    start_pos=start_pos,
                    context_len=2 if use_kv_cache else 0,
                    use_kv_cache=use_kv_cache,
                    a_cfg_scale=eff_cfg,
                    u_cfg_scale=0.0,
                )
        return x_t

    def _decode_latents(self, latent_block: Any):
        import torch

        assert self._s_r_unsq is not None and self._s_r_feats_expanded is not None
        s_r_d = (self._s_r_unsq + latent_block.to(dtype=self.dec_dtype)).reshape(
            self.block_frames, -1
        )
        with torch.autocast(device_type="cuda", enabled=False):
            img, _ = self.model.motion_autoencoder.dec(
                s_r_d, alpha=None, feats=self._s_r_feats_expanded
            )
        return img.reshape(1, self.block_frames, *img.shape[1:])

    def prime(self, avatar_wa_50: Any | None = None, *, decode: bool = False) -> list[np.ndarray]:
        """Initialize KV cache and run the 50-frame primer."""
        import torch

        if self._r_s is None:
            raise RuntimeError("call set_reference() before prime()")
        seq0 = self.primer_frames
        if avatar_wa_50 is None:
            avatar_wa_50, _ = self.silence_slice(0, seq0)
        elif avatar_wa_50.shape[1] < seq0:
            pad_n = seq0 - avatar_wa_50.shape[1]
            tail, _ = self.silence_slice(0, pad_n)
            avatar_wa_50 = torch.cat([avatar_wa_50, tail], dim=1)
        else:
            avatar_wa_50 = avatar_wa_50[:, :seq0, :]

        null_wa = torch.zeros_like(avatar_wa_50)
        null_motion = torch.zeros((1, seq0, self.dim_w), device=self.device, dtype=torch.float32)

        with torch.inference_mode():
            self.model.initialize_kv_cache(batch_size=1, dtype=torch.float32, device=self.device)
            x_t = torch.randn(
                (1, seq0, self.dim_w),
                device=self.device,
                dtype=torch.float32,
                generator=self._rng,
            )
            pc_c, pc_wr, pc_adaLN = self.model.prepare_cfg_condition(
                avatar_wa_50, null_wa, null_motion, self._r_s, seq_len=seq0, context_len=0
            )
            x_t = self._run_denoise_steps(
                x_t,
                precomputed_c=pc_c,
                precomputed_wr=pc_wr,
                precomputed_adaLN=pc_adaLN,
                start_pos=0,
                use_kv_cache=False,
            )
            self.model.update_kv_cache(
                final_latents=x_t,
                precomputed_c=pc_c,
                precomputed_wr=pc_wr,
                precomputed_adaLN=pc_adaLN,
                start_pos=0,
            )
            self._prev_tail = x_t[:, -2:, :]
            self._last_wa_tail = avatar_wa_50[:, -2:, :]
            self._last_user_wa_tail = None
            self._last_user_motion_tail = None
            self._pos = seq0

            if not decode:
                return []
            blocks: list[np.ndarray] = []
            for start in range(0, seq0, self.block_frames):
                pix = self._decode_latents(x_t[:, start : start + self.block_frames, :])
                blocks.append(pixels_to_rgb24(pix))
            return blocks

    @property
    def pos(self) -> int:
        return int(self._pos)

    def maybe_reanchor_idle(self, *, threshold: int = 600) -> bool:
        """Reset RoPE KV cache during quiet gaps between turns before hitting mid-speech reanchor."""
        if self._prev_tail is None or self._pos < int(threshold):
            return False
        self.reanchor()
        return True

    def reanchor(self) -> None:
        """Reset KV cache cleanly before RoPE approaches max_seq_len=1024."""
        import torch

        wa_50, _ = self.silence_slice(0, self.primer_frames)
        if self._last_wa_tail is not None:
            wa_50 = torch.cat([self._last_wa_tail, wa_50[:, 2:, :]], dim=1)
        self.prime(wa_50, decode=False)

    def step_block(
        self,
        avatar_wa_10: Any,
        *,
        user_wa_10: Any | None = None,
        user_motion_10: Any | None = None,
        reactive: bool = False,
        block_idx: int = 0,
        sync_timing: bool = False,
    ) -> tuple[np.ndarray, BlockStats]:
        """Generate one 10-frame (400 ms) RGB24 block ``[10, 512, 512, 3]``.

        When ``reactive=True`` and ``user_wa_10`` (and optional ``user_motion_10``) are
        provided, runs AvatarForcing's native reactive listener conditioning using a
        batch=2 CFG pass (0 GB extra VRAM, same speed as speech rendering).
        """
        import torch

        if self._prev_tail is None:
            self.prime(decode=False)

        reanchored = False
        if self._pos + self.block_frames >= REANCHOR_POS_LIMIT:
            self.reanchor()
            reanchored = True

        if avatar_wa_10.shape[1] != self.block_frames:
            raise ValueError(
                f"expected {self.block_frames} feature frames, got {avatar_wa_10.shape[1]}"
            )

        assert self._last_wa_tail is not None
        wa_12 = torch.cat([self._last_wa_tail, avatar_wa_10], dim=1)
        use_reactive = bool(reactive and (user_wa_10 is not None or user_motion_10 is not None))
        if use_reactive:
            if user_wa_10 is not None:
                u_wa_tail = (
                    self._last_user_wa_tail
                    if self._last_user_wa_tail is not None
                    else torch.zeros_like(user_wa_10[:, :2, :])
                )
                user_wa_12 = torch.cat([u_wa_tail, user_wa_10], dim=1)
            else:
                user_wa_12 = torch.zeros_like(wa_12)
            if user_motion_10 is not None:
                u_mot_tail = (
                    self._last_user_motion_tail
                    if self._last_user_motion_tail is not None
                    else torch.zeros_like(user_motion_10[:, :2, :])
                )
                user_motion_12 = torch.cat([u_mot_tail, user_motion_10], dim=1)
            else:
                user_motion_12 = torch.zeros(
                    (1, self.block_frames + 2, self.dim_w), device=self.device, dtype=torch.float32
                )
        else:
            null_wa = torch.zeros_like(wa_12)
            null_motion = torch.zeros(
                (1, self.block_frames + 2, self.dim_w), device=self.device, dtype=torch.float32
            )

        if sync_timing:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        with torch.inference_mode():
            start_pos = self._pos - 2
            noise = torch.randn(
                (1, self.block_frames, self.dim_w),
                device=self.device,
                dtype=torch.float32,
                generator=self._rng,
            )
            x_t = torch.cat([self._prev_tail, noise], dim=1)
            if use_reactive:
                pc_c, pc_wr, pc_adaLN = self._prepare_reactive_cfg_condition(
                    wa_12,
                    user_wa_12,
                    user_motion_12,
                    self._r_s,
                    seq_len=self.block_frames,
                    context_len=2,
                )
                x_t = self._run_denoise_steps(
                    x_t,
                    precomputed_c=pc_c,
                    precomputed_wr=pc_wr,
                    precomputed_adaLN=pc_adaLN,
                    start_pos=start_pos,
                    use_kv_cache=True,
                    cfg_scale=self.u_cfg_scale,
                )
            else:
                pc_c, pc_wr, pc_adaLN = self.model.prepare_cfg_condition(
                    wa_12, null_wa, null_motion, self._r_s, seq_len=self.block_frames, context_len=2
                )
                x_t = self._run_denoise_steps(
                    x_t,
                    precomputed_c=pc_c,
                    precomputed_wr=pc_wr,
                    precomputed_adaLN=pc_adaLN,
                    start_pos=start_pos,
                    use_kv_cache=True,
                )
            if sync_timing:
                torch.cuda.synchronize(self.device)
            t1 = time.perf_counter()

            self.model.update_kv_cache(
                final_latents=x_t,
                precomputed_c=pc_c,
                precomputed_wr=pc_wr,
                precomputed_adaLN=pc_adaLN,
                start_pos=start_pos,
            )
            if sync_timing:
                torch.cuda.synchronize(self.device)
            t2 = time.perf_counter()

            pix = self._decode_latents(x_t[:, -self.block_frames :, :])
            if getattr(self, "sharpen", 0.0) > 0.0:
                import torch.nn.functional as F

                p4 = pix.squeeze(0).float()
                blurred = F.avg_pool2d(F.pad(p4, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1, padding=0)
                pix = (p4 + float(self.sharpen) * (p4 - blurred)).clamp(-1.0, 1.0)
            rgb_u8 = pixels_to_rgb24(pix)
            if sync_timing:
                torch.cuda.synchronize(self.device)
            t3 = time.perf_counter()

        self._prev_tail = x_t[:, -2:, :]
        self._last_wa_tail = wa_12[:, -2:, :]
        if use_reactive:
            self._last_user_wa_tail = user_wa_12[:, -2:, :] if user_wa_10 is not None else None
            self._last_user_motion_tail = user_motion_12[:, -2:, :] if user_motion_10 is not None else None
        else:
            self._last_user_wa_tail = None
            self._last_user_motion_tail = None
        self._pos += self.block_frames

        flow_s = t1 - t0
        kv_s = t2 - t1
        decode_s = t3 - t2
        total_s = t3 - t0
        fps = self.block_frames / total_s if total_s > 0 else 0.0
        rtf = total_s / (self.block_frames / self.fps)
        peak_gb = round(torch.cuda.max_memory_allocated(self.device) / (2**30), 2)

        return rgb_u8, BlockStats(
            block_idx=block_idx,
            frames=self.block_frames,
            flow_s=round(flow_s, 4),
            kv_s=round(kv_s, 4),
            decode_s=round(decode_s, 4),
            total_s=round(total_s, 4),
            fps=round(fps, 2),
            realtime_factor=round(rtf, 3),
            peak_alloc_gb=peak_gb,
            reanchored=reanchored,
        )
