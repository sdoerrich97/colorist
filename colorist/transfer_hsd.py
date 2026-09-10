"""
xAILab Bamberg
University of Bamberg

@description:
HSD (hue-saturation-density) color space transfer, with support for PIL, numpy and torch inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from colorist._colorspaces import hsd2rgb, rgb2hsd
from colorist._dispatch import apply_pairwise_transfer
from colorist._matching import apply_matching


def transfer_hsd(
    source: Image.Image | np.ndarray | torch.Tensor | list,
    reference: Image.Image | np.ndarray | torch.Tensor | list,
    channels: list[int] = [0, 1, 2],
    method: str = "mean_std",
    **kwargs,
) -> Image.Image | np.ndarray | torch.Tensor | list:
    """Transfer reference color statistics onto the source in HSD.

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
        _transfer_hsd_single,
        channels,
        method,
        **kwargs,
    )


def _transfer_hsd_single(
    source: np.ndarray,
    reference: np.ndarray,
    channels: list[int],
    method: str,
    **kwargs,
) -> np.ndarray:
    """Transfer HSD (hue-saturation-density) colors for one image pair in [0, 1] range."""
    source_hsd = rgb2hsd(source)
    reference_hsd = rgb2hsd(reference)

    output_hsd = apply_matching(
        source_hsd,
        reference_hsd,
        channels=channels,
        method=method,
    )

    output_hsd[:, :, 0] = np.clip(output_hsd[:, :, 0], 0, 1)  # hue
    output_hsd[:, :, 1] = np.clip(output_hsd[:, :, 1], 0, 1)  # saturation
    output_hsd[:, :, 2] = np.clip(output_hsd[:, :, 2], 0, 3)  # optical density

    output = hsd2rgb(output_hsd)

    return np.clip(output, 0, 1)
