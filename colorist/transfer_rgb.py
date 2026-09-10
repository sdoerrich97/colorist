"""
xAILab Bamberg
University of Bamberg

@description:
RGB (native) color space transfer, with support for PIL, numpy and torch inputs.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from PIL import Image

from colorist._dispatch import apply_pairwise_transfer
from colorist._matching import apply_matching

logger = logging.getLogger(__name__)


def transfer_rgb(
    source: Image.Image | np.ndarray | torch.Tensor | list,
    reference: Image.Image | np.ndarray | torch.Tensor | list,
    channels: list[int] = [0, 1, 2],
    method: str = "mean_std",
    **kwargs,
) -> Image.Image | np.ndarray | torch.Tensor | list:
    """Transfer the color statistics of the reference onto the source in RGB (native).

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
        _transfer_rgb_single,
        channels,
        method,
        **kwargs,
    )


def _transfer_rgb_single(
    source: np.ndarray,
    reference: np.ndarray,
    channels: list[int],
    method: str,
    **kwargs,
) -> np.ndarray:
    """Transfer RGB (native) colors for one image pair in [0, 1] range."""
    # A single-channel image has only channel 0 to match; asking for [0, 1, 2]
    # would index past the end.
    if source.shape[2] == 1:
        channels = [0]

    output = apply_matching(
        source.astype(np.float64),
        reference.astype(np.float64),
        channels=channels,
        method=method,
    )

    return np.clip(output, 0, 1)
