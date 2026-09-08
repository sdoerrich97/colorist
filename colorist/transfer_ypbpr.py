"""
xAILab Bamberg
University of Bamberg

@description:
YPbPr color space transfer, with support for PIL, numpy and torch inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2ypbpr, ypbpr2rgb

from colorist._dispatch import apply_pairwise_transfer
from colorist._matching import apply_matching


def transfer_ypbpr(
    source: Image.Image | np.ndarray | torch.Tensor | list,
    reference: Image.Image | np.ndarray | torch.Tensor | list,
    channels: list[int] = [0, 1, 2],
    method: str = "mean_std",
    **kwargs,
) -> Image.Image | np.ndarray | torch.Tensor | list:
    """Transfer the color statistics of the reference onto the source in YPbPr.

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
        _transfer_ypbpr_single,
        channels,
        method,
        **kwargs,
    )


def _transfer_ypbpr_single(
    source: np.ndarray,
    reference: np.ndarray,
    channels: list[int],
    method: str,
    **kwargs,
) -> np.ndarray:
    """Transfer YPbPr colors for one image pair in [0, 1] range."""
    source_ypbpr = rgb2ypbpr(source)
    reference_ypbpr = rgb2ypbpr(reference)

    output_ypbpr = apply_matching(
        source_ypbpr,
        reference_ypbpr,
        channels=channels,
        method=method,
    )

    output = ypbpr2rgb(output_ypbpr)

    return np.clip(output, 0, 1)
