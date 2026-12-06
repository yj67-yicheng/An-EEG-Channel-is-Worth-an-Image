"""Shared EEG-to-heatmap image renderer.

Inputs must be pre-scaled to the '100 µV unit' (signal / 100).
No normalization is applied here — CBraMod recipe.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .heatmap import univariate_heatmap_array

HEATMAP_PATCH_SIZE: int = 100
IMAGE_SIZE: int = 224


def signal_to_heatmap_1ch(
    signal: np.ndarray,
    patch_size: int = HEATMAP_PATCH_SIZE,
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """1D float32 numpy array (pre-scaled /100) -> (image_size, image_size) single-channel.

    This is the pre-replicate core. The heatmap cache stores this single channel
    (RGB is replicated at load) to avoid a 3x storage blow-up.
    """
    heat = univariate_heatmap_array(signal, patch_size=patch_size)
    t = torch.from_numpy(heat).unsqueeze(0).unsqueeze(0)  # (1, 1, H0, W0)
    t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return t.squeeze(0).squeeze(0)  # (image_size, image_size)


def signals_to_heatmaps_1ch(
    signals: torch.Tensor,
    patch_size: int = HEATMAP_PATCH_SIZE,
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Batch of 1D signals (N, signal_len), pre-scaled /100 -> (N, image_size, image_size).

    Single-channel (pre-replicate) core. Uses identical reshape semantics to
    univariate_heatmap_array: x[:patch_num*patch_size].reshape(patch_num, patch_size).
    Row i is a contiguous, phase-aligned chunk of `patch_size` samples; row i+1 is
    the same phase one period later.
    """
    signals = signals.float()
    usable = signals.shape[-1] // patch_size * patch_size
    if usable <= 0:
        raise ValueError(
            f"signal length {signals.shape[-1]} smaller than heatmap patch size {patch_size}"
        )
    patch_num = usable // patch_size
    heat = signals[:, :usable].reshape(signals.shape[0], patch_num, patch_size).unsqueeze(1)  # (N, 1, patch_num, patch_size)
    imgs = F.interpolate(heat, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return imgs.squeeze(1)  # (N, image_size, image_size)


def signal_to_image(
    signal: np.ndarray,
    patch_size: int = HEATMAP_PATCH_SIZE,
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """1D float32 numpy array (pre-scaled /100) -> (3, image_size, image_size) tensor."""
    heat = signal_to_heatmap_1ch(signal, patch_size=patch_size, image_size=image_size)
    return heat.unsqueeze(0).expand(3, -1, -1).contiguous()


def signals_to_images(
    signals: torch.Tensor,
    patch_size: int = HEATMAP_PATCH_SIZE,
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Batch of 1D signals (N, signal_len), pre-scaled /100 -> (N, 3, image_size, image_size)."""
    heat = signals_to_heatmaps_1ch(signals, patch_size=patch_size, image_size=image_size)
    return heat.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
