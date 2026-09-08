"""
xAILab Bamberg
University of Bamberg

@description:
HSI (hue-saturation-intensity) color space transfer, with support for PIL, numpy and torch inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from colorist._colorspaces import hsi2rgb, rgb2hsi
from colorist._dispatch import apply_pairwise_transfer
from colorist._matching import apply_matching


def transfer_hsi(
    source: Image.Image | np.ndarray | torch.Tensor | list,
    reference: Image.Image | np.ndarray | torch.Tensor | list,
    channels: list[int] = [0, 1, 2],
    method: str = "mean_std",
    **kwargs,
) -> Image.Image | np.ndarray | torch.Tensor | list:
    """Transfer reference color statistics onto the source in HSI.

    Accepts a single image or a batch on either side; a single image is
    broadcast against a batch.

    Args:
        source: Source image(s) (PIL, numpy, torch, or a list of these).
        reference: Reference image(s) supplying the target color statistics.
        channels: Channel indices to match.
        method: Statistical matching method ('mean_std', 'histogram', 'ehm').
        **kwargs: Forwarded to the matching step.

    Returns:
        Transferred image(s) in the same format as the source input.
    """
    return apply_pairwise_transfer(
        source,
        reference,
        _transfer_hsi_single,
        channels,
        method,
        **kwargs,
    )


def _transfer_hsi_single(
    source: np.ndarray,
    reference: np.ndarray,
    channels: list[int],
    method: str,
    **kwargs,
) -> np.ndarray:
    """Transfer HSI (hue-saturation-intensity) colors for one image pair in [0, 1] range."""
    source_hsi = rgb2hsi(source)
    reference_hsi = rgb2hsi(reference)

    output_hsi = apply_matching(
        source_hsi,
        reference_hsi,
        channels=channels,
        method=method,
    )

    output_hsi = np.clip(output_hsi, 0, 1)

    output = hsi2rgb(output_hsi)

    return np.clip(output, 0, 1)
