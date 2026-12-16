# SPDX-License-Identifier: Apache-2.0
# Fast-path kernel rewrites adapted from johnrobinsn/avatarforcing-mlx (decoder_fast.py),
# originally derived from TaekyungKi/AvatarForcing (CC BY-NC 4.0).
"""Exact pure-PyTorch fast-path rewrites for AvatarForcing's MotionAutoencoder decoder.

Replaces three bottlenecks in upstream ``models.avatarforcing.styledecoder``:
1. ``ModulatedConv2d``: avoids grouped per-sample convs (``groups=B``) by using
   StyleGAN2 ``fused_modconv=False`` (scale input by style -> single shared conv
   -> scale output by demod).
2. ``upfirdn2d``: replaces single-channel ``(B*C, 1, H, W)`` conv with a
   depthwise ``groups=C`` conv / strided ``conv_transpose2d``.
3. ``ToFlow``: caches the ``[-1, 1]`` base warp grid per ``(size, dtype, device)``
   instead of rebuilding it with NumPy on CPU every forward call.
"""

from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn.functional as F

_PATCHED_MODULES: dict[int, dict[str, Any]] = {}
_GRIDS: dict[tuple[int, torch.dtype, str], torch.Tensor] = {}


def _modconv_forward(self: Any, input: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    batch, in_channel, _height, _width = input.shape
    style = self.modulation(style)
    weight = self.scale * self.weight[0]
    x = input * style.view(batch, in_channel, 1, 1)

    if self.upsample:
        out = F.conv_transpose2d(x, weight.transpose(0, 1), padding=0, stride=2)
    elif self.downsample:
        out = F.conv2d(self.blur(x), weight, padding=0, stride=2)
    else:
        out = F.conv2d(x, weight, padding=self.padding)

    if self.demodulate:
        w2 = weight.pow(2).sum([2, 3])
        demod = torch.rsqrt(style.pow(2) @ w2.t() + 1e-8)
        out = out * demod.view(batch, self.out_channel, 1, 1)

    if self.upsample:
        out = self.blur(out)
    return out


def _upfirdn2d(
    input: torch.Tensor,
    kernel: torch.Tensor,
    up: int = 1,
    down: int = 1,
    pad: tuple[int, int] = (0, 0),
) -> torch.Tensor:
    _b, channels, height, _width = input.shape
    kh, kw = kernel.shape
    p0, p1 = pad
    if up > 1:
        wt = kernel.to(dtype=input.dtype, device=input.device).view(1, 1, kh, kw).expand(channels, 1, kh, kw)
        out = F.conv_transpose2d(input, wt, stride=up, groups=channels)
        lo = kh - 1 - p0
        hi_len = height * up + p0 + p1 - kh + 1
        if lo < 0:
            out = F.pad(out, [-lo, 0, -lo, 0])
            lo = 0
        need = lo + hi_len
        if need > out.shape[-1]:
            out = F.pad(out, [0, need - out.shape[-1], 0, need - out.shape[-2]])
        out = out[:, :, lo : lo + hi_len, lo : lo + hi_len]
    else:
        w = torch.flip(kernel, [0, 1]).to(dtype=input.dtype, device=input.device).view(1, 1, kh, kw).expand(channels, 1, kh, kw)
        out = F.pad(input, [max(p0, 0), max(p1, 0), max(p0, 0), max(p1, 0)])
        if p0 < 0 or p1 < 0:
            out = out[
                :,
                :,
                max(-p0, 0) : out.shape[2] - max(-p1, 0),
                max(-p0, 0) : out.shape[3] - max(-p1, 0),
            ]
        out = F.conv2d(out, w, groups=channels)
    return out[:, :, ::down, ::down]


def _base_grid(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (n, dtype, str(device))
    cached = _GRIDS.get(key)
    if cached is None:
        xs = torch.linspace(-1, 1, n, dtype=torch.float64)
        gx, gy = torch.meshgrid(xs, xs, indexing="xy")
        grid = torch.stack([gx, gy], dim=2).unsqueeze(0).to(torch.float32)
        cached = grid.to(device=device, dtype=dtype)
        _GRIDS[key] = cached
    return cached


def _toflow_forward(
    self: Any,
    input: torch.Tensor,
    style: torch.Tensor,
    feat: torch.Tensor,
    skip: torch.Tensor | None = None,
):
    out = self.conv(input, style)
    out = out + self.bias
    if skip is not None:
        out = out + self.upsample(skip)
    sampler = torch.tanh(out[:, 0:2, :, :])
    mask = torch.sigmoid(out[:, 2:3, :, :])
    flow = sampler.permute(0, 2, 3, 1) + _base_grid(input.size(2), sampler.dtype, input.device)
    feat_warp = F.grid_sample(feat.to(flow.dtype), flow, align_corners=False) * mask
    return feat_warp, feat_warp + input * (1.0 - mask), out, flow


def patch_styledecoder(sd_module: types.ModuleType) -> bool:
    """Monkey-patch ``styledecoder`` in place. Returns True if newly patched."""
    key = id(sd_module)
    if key in _PATCHED_MODULES:
        return False
    _PATCHED_MODULES[key] = {
        "modconv": sd_module.ModulatedConv2d.forward,
        "upfirdn2d": sd_module.upfirdn2d,
        "toflow": sd_module.ToFlow.forward,
    }
    sd_module.ModulatedConv2d.forward = _modconv_forward
    sd_module.upfirdn2d = _upfirdn2d
    sd_module.ToFlow.forward = _toflow_forward
    return True


def unpatch_styledecoder(sd_module: types.ModuleType) -> bool:
    """Restore original ``styledecoder`` methods if patched."""
    orig = _PATCHED_MODULES.pop(id(sd_module), None)
    if orig is None:
        return False
    sd_module.ModulatedConv2d.forward = orig["modconv"]
    sd_module.upfirdn2d = orig["upfirdn2d"]
    sd_module.ToFlow.forward = orig["toflow"]
    return True
