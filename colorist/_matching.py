"""
xAILab Bamberg
University of Bamberg

@description:
Color matching functions for colorist_v2.
These are the same as in colorist, working with numpy arrays.
"""

import numpy as np
import torch


def _match_cumulative_cdf(source_channel, reference_channel):
    """
    Return modified source array so that the cumulative density function of
    its values matches the cumulative density function of the reference.

    Args:
        source_channel: Single channel of the source image as numpy array
        reference_channel: Single channel of the reference image as numpy array

    Returns:
        Modified source channel with matched cumulative distribution
    """
    source_shape = source_channel.shape
    source_channel = source_channel.ravel()
    reference_channel = reference_channel.ravel()

    # Get the set of unique pixel values and their corresponding indices and counts
    s_values, s_idx, s_counts = np.unique(source_channel, return_inverse=True, return_counts=True)
    r_values, r_counts = np.unique(reference_channel, return_counts=True)

    # Compute the cumulative distribution functions (CDFs)
    s_quantiles = np.cumsum(s_counts).astype(np.float64)
    s_quantiles /= s_quantiles[-1]
    r_quantiles = np.cumsum(r_counts).astype(np.float64)
    r_quantiles /= r_quantiles[-1]

    # Interpolate to map source pixel values to reference pixel values
    interp_r_values = np.interp(s_quantiles, r_quantiles, r_values)

    return interp_r_values[s_idx].reshape(source_shape)


def match_histogram(source, reference, channels=[0, 1, 2]):
    """
    Matches the histogram of the source image to the reference image.

    Args:
        source: Source image as numpy array
        reference: Reference image as numpy array
        channels: List of channels to match (default: [0, 1, 2])

    Returns:
        Image with matched histogram
    """
    if not isinstance(source, np.ndarray) or not isinstance(reference, np.ndarray):
        raise TypeError("Source and reference must be numpy arrays.")

    # Start from a copy so channels outside `channels` pass through
    # unchanged. Starting from zeros silently blacked them out.
    matched = source.astype(np.float64, copy=True)
    for channel in channels:
        matched_channel = _match_cumulative_cdf(source[..., channel], reference[..., channel])
        matched[..., channel] = matched_channel

    return matched


def _match_mean_std_channel(source_channel, reference_channel, eps=1e-8):
    """
    Match the mean and standard deviation of a source channel to a reference channel.

    Args:
        source_channel: Single channel of the source image as numpy array
        reference_channel: Single channel of the reference image as numpy array
        eps: Small value to avoid division by zero (default: 1e-8)

    Returns:
        Modified source channel with matched mean and standard deviation
    """
    source_shape = source_channel.shape
    source_channel = source_channel.ravel()
    reference_channel = reference_channel.ravel()

    mean_s = np.mean(source_channel)
    std_s = np.std(source_channel)
    mean_r = np.mean(reference_channel)
    std_r = np.std(reference_channel)

    result = (source_channel - mean_s) * (std_r / (std_s + eps)) + mean_r

    return result.reshape(source_shape)


def match_mean_std(source, reference, channels=[0, 1, 2]):
    """
    Matches the mean and standard deviation of the source channel to the reference channel.

    Args:
        source: Source image as numpy array
        reference: Reference image as numpy array
        channels: List of channels to match (default: [0, 1, 2])

    Returns:
        Image with matched mean and standard deviation
    """
    if not isinstance(source, np.ndarray) or not isinstance(reference, np.ndarray):
        raise TypeError("Source and reference must be numpy arrays.")

    # Start from a copy so channels outside `channels` pass through
    # unchanged. Starting from zeros silently blacked them out.
    matched = source.astype(np.float64, copy=True)
    for channel in channels:
        matched_channel = _match_mean_std_channel(source[:, :, channel], reference[:, :, channel])
        matched[..., channel] = matched_channel

    return matched


def _match_ehm_channel(source_channel, reference_channel):
    """
    Exact Histogram Matching (EHM) using Sort-Matching algorithm.

    This implements the differentiable histogram matching from:
    "Exact Feature Distribution Matching for Arbitrary Style Transfer and Domain Adaptation"
    https://arxiv.org/abs/2203.07740

    The algorithm:
    1. Sort both source and reference channels
    2. Get inverse sorting indices for source
    3. Apply: source + sorted_reference[inverse_indices] - source (no gradient)

    Args:
        source_channel: Single channel of the source image as numpy array
        reference_channel: Single channel of the reference image as numpy array

    Returns:
        Modified source channel with exact matched distribution
    """
    source_shape = source_channel.shape
    source_flat = source_channel.ravel()
    reference_flat = reference_channel.ravel()

    # Convert to torch for sorting operations
    source_tensor = torch.from_numpy(source_flat).float()
    reference_tensor = torch.from_numpy(reference_flat).float()

    # Sort source values and get indices
    sorted_source, index_source = torch.sort(source_tensor)

    # Sort reference values
    sorted_reference, _ = torch.sort(reference_tensor)

    # Get inverse indices to map back to original positions
    inverse_index = index_source.argsort(-1)

    # Apply EHM: x + sorted_y[inverse_indices] - x.detach()
    # The detach() prevents gradients flowing through the source values
    matched_tensor = (
        source_tensor + sorted_reference.gather(-1, inverse_index) - source_tensor.detach()
    )

    # Convert back to numpy
    matched = matched_tensor.numpy()

    return matched.reshape(source_shape)


def match_ehm(source, reference, channels=[0, 1, 2]):
    """
    Exact Histogram Matching (EHM) using Sort-Matching algorithm.

    This method performs exact histogram matching that is faster than traditional
    histogram matching and supports gradient back-propagation in deep learning models.

    Based on: "Exact Feature Distribution Matching for Arbitrary Style Transfer
    and Domain Adaptation" https://arxiv.org/abs/2203.07740

    Args:
        source: Source image as numpy array
        reference: Reference image as numpy array
        channels: List of channels to match (default: [0, 1, 2])

    Returns:
        Image with exact matched distribution
    """
    if not isinstance(source, np.ndarray) or not isinstance(reference, np.ndarray):
        raise TypeError("Source and reference must be numpy arrays.")

    # Start from a copy so channels outside `channels` pass through
    # unchanged. Starting from zeros silently blacked them out.
    matched = source.astype(np.float64, copy=True)
    for channel in channels:
        matched_channel = _match_ehm_channel(source[:, :, channel], reference[:, :, channel])
        matched[..., channel] = matched_channel

    return matched


# The statistical matching methods evaluated in the paper. 'mean_std' is the
# published Colorist default; 'histogram' and 'ehm' are the two comparison
# baselines from the matching-method study.
MATCHING_METHODS = {
    "mean_std": match_mean_std,
    "histogram": match_histogram,
    "ehm": match_ehm,
}


def apply_matching(
    source: np.ndarray,
    reference: np.ndarray,
    channels: list[int] = [0, 1, 2],
    method: str = "mean_std",
) -> np.ndarray:
    """Match the reference's per-channel statistics onto the source.

    This is the single entry point every ``transfer_<space>`` function routes
    through, once the images are in that space.

    Args:
        source: Source image [H, W, C] in the working color space.
        reference: Reference image [H, W, C] supplying the target statistics.
        channels: Channel indices to match; others pass through untouched.
        method: One of 'mean_std' (published default), 'histogram', 'ehm'.

    Returns:
        The matched image, same shape as ``source``.

    Raises:
        ValueError: If ``method`` is not a known matching method.
    """
    if method not in MATCHING_METHODS:
        raise ValueError(
            f"Unknown matching method: {method}. Expected one of {sorted(MATCHING_METHODS)}."
        )

    return MATCHING_METHODS[method](source, reference, channels=channels)
