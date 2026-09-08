"""
xAILab Bamberg
University of Bamberg

@description:
Shared batching and broadcasting logic for the per-color-space transfer
functions.

Every ``transfer_<space>`` entry point accepts the same input formats (PIL,
numpy, torch; single image or batch) and differs only in the color-space
conversion applied around the statistical match. That common wrapper lives
here so the per-space modules stay thin and cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from PIL import Image

from colorist._utils import ensure_01_range, finalize_output, prepare_input


def apply_pairwise_transfer(
    source: Image.Image | np.ndarray | torch.Tensor | list,
    reference: Image.Image | np.ndarray | torch.Tensor | list,
    single_fn: Callable[..., np.ndarray],
    channels: list[int],
    method: str,
    **kwargs,
) -> Image.Image | np.ndarray | torch.Tensor | list:
    """Broadcast a single-pair transfer over the supported input layouts.

    Handles single-to-single, single-to-batch, batch-to-single and pairwise
    batch-to-batch, converting inputs to [0, 1] numpy arrays and restoring the
    caller's original format on the way out.

    Args:
        source: Source image(s).
        reference: Reference image(s).
        single_fn: Callable applying the transfer to one (source, reference)
            numpy pair, with signature
            ``(source, reference, channels, method, **kwargs)``.
        channels: Channel indices to match.
        method: Statistical matching method ('mean_std', 'histogram', 'ehm').
        **kwargs: Forwarded to ``single_fn``.

    Returns:
        Transferred image(s) in the same format as the source input.

    Raises:
        ValueError: If the source and reference batch sizes are incompatible.
    """
    source_list, reference_list, metadata = prepare_input(source, reference)

    source_list = [ensure_01_range(img, metadata["source_range"]) for img in source_list]
    reference_list = [
        ensure_01_range(img, metadata["reference_range"], warn=False) for img in reference_list
    ]

    n_source = len(source_list)
    n_reference = len(reference_list)

    if n_source == 1 and n_reference > 1:
        pairs = ((source_list[0], ref) for ref in reference_list)
    elif n_source > 1 and n_reference == 1:
        pairs = ((src, reference_list[0]) for src in source_list)
    else:
        if n_source != n_reference:
            raise ValueError(
                f"Number of source images ({n_source}) must match number of reference "
                f"images ({n_reference}), or one of them must be 1."
            )
        pairs = zip(source_list, reference_list, strict=True)  # type: ignore[assignment]

    results = [single_fn(src, ref, channels, method, **kwargs) for src, ref in pairs]

    # finalize_output decides single-vs-batch purely from the source. When one
    # source is broadcast over several references the result is a batch even
    # though the source was not, and without this the extra outputs would be
    # silently dropped and only the first returned.
    if len(results) > 1 and not metadata["source_is_batch"]:
        metadata = {**metadata, "source_is_batch": True, "source_was_list": False}

    return finalize_output(results, metadata)
