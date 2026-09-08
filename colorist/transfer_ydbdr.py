"""
xAILab Bamberg
University of Bamberg

@description:
YDbDr color space transfer, with support for PIL, numpy and torch inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2ydbdr, ydbdr2rgb

from colorist._dispatch import apply_pairwise_transfer
from colorist._matching import apply_matching


def transfer_ydbdr(
    source: Image.Image | np.ndarray | torch.Tensor | list,
    reference: Image.Image | np.ndarray | torch.Tensor | list,
    channels: list[int] = [0, 1, 2],
    method: str = "mean_std",
    **kwargs,
) -> Image.Image | np.ndarray | torch.Tensor | list:
    """Transfer the color statistics of the reference onto the source in YDbDr.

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
        _transfer_ydbdr_single,
        channels,
        method,
        **kwargs,
    )


def _transfer_ydbdr_single(
    source: np.ndarray,
    reference: np.ndarray,
    channels: list[int],
    method: str,
    **kwargs,
) -> np.ndarray:
    """Transfer YDbDr colors for one image pair in [0, 1] range."""
    source_ydbdr = rgb2ydbdr(source)
    reference_ydbdr = rgb2ydbdr(reference)

    output_ydbdr = apply_matching(
        source_ydbdr,
        reference_ydbdr,
        channels=channels,
        method=method,
    )

    output = ydbdr2rgb(output_ydbdr)

    return np.clip(output, 0, 1)
