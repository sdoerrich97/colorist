"""
xAILab Bamberg
University of Bamberg

@description:
CIELAB color space transfer, with support for PIL, numpy and torch inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

from colorist._dispatch import apply_pairwise_transfer
from colorist._matching import apply_matching


def transfer_lab(
    source: Image.Image | np.ndarray | torch.Tensor | list,
    reference: Image.Image | np.ndarray | torch.Tensor | list,
    channels: list[int] = [0, 1, 2],
    method: str = "mean_std",
    **kwargs,
) -> Image.Image | np.ndarray | torch.Tensor | list:
    """Transfer the color statistics of the reference onto the source in CIELAB.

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
        _transfer_lab_single,
        channels,
        method,
        **kwargs,
    )


def _transfer_lab_single(
    source: np.ndarray,
    reference: np.ndarray,
    channels: list[int],
    method: str,
    **kwargs,
) -> np.ndarray:
    """Transfer CIELAB colors for one image pair in [0, 1] range."""
    source_lab = rgb2lab(source)
    reference_lab = rgb2lab(reference)

    output_lab = apply_matching(
        source_lab,
        reference_lab,
        channels=channels,
        method=method,
    )

    output = lab2rgb(output_lab)

    return np.clip(output, 0, 1)
