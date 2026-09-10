"""
xAILab Bamberg
University of Bamberg

@description:
Torchvision v2 compatible transforms for color transfer augmentation.

This module provides:
- ``ReferenceImage``: a custom TVTensor marking reference images
- ``RandomColorTransfer``: a v2.Transform that randomly applies color
  transfer from a reference image with a configurable probability

The transfer is configured on two axes: the color space the match is performed
in (thirteen supported, ``'rgb'`` by default) and the statistical matching
method (``'mean_std'`` by default, with ``'histogram'`` and ``'ehm'`` available
as the comparison baselines from the paper's matching study).

Usage with ``ColorTransferDataset``::

    from colorist.transforms import RandomColorTransfer
    from colorist.datasets import ColorTransferDataset
    from torchvision.transforms import v2

    base_dataset = ...  # any dataset returning (image, label)
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        RandomColorTransfer(color_space='rgb', method='mean_std', p=0.3),
        v2.Normalize(mean=[...], std=[...]),
    ])
    dataset = ColorTransferDataset(base_dataset, transform=transform)
"""

from typing import Any

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

# Mapping of color space names to transfer functions. Sourced from the package
# registry so this cannot drift out of sync with colorist._factory.
from colorist._factory import _COLOR_SPACES as COLOR_SPACE_TRANSFER_FUNCTIONS
from colorist._matching import MATCHING_METHODS

# ------------------------------------------------------------------
# Custom metadata class to mark reference images
# ------------------------------------------------------------------


class ReferenceImage(tv_tensors.Image):
    """Custom TVTensor that marks an image as a *reference* for
    color transfer.  Other transforms (ToImage, ToDtype, Normalize,
    Resize …) treat it as a regular image, but
    ``RandomColorTransfer`` knows to use it as the style target
    and never modify it in-place.
    """

    pass


# ------------------------------------------------------------------
# SourceOnlyTransform wrapper
# ------------------------------------------------------------------

# Transforms that only accept a single image / video as input
SINGLE_IMAGE_TRANSFORMS = (
    v2.RandAugment,
    v2.AutoAugment,
    v2.TrivialAugmentWide,
    v2.AugMix,
)


class SourceOnlyTransform(v2.Transform):
    """Wrap a transform so it is applied only to the *source* image,
    leaving ``ReferenceImage`` tensors untouched.

    This is required for transforms like ``RandAugment`` that raise
    an error when they receive more than one image.  By stripping
    ``ReferenceImage`` inputs before the wrapped transform and
    re-inserting them afterwards, the pipeline works with both
    single-image and two-image (color-transfer) modes.

    Args:
        transform: The inner transform to wrap.
    """

    def __init__(self, transform):
        super().__init__()
        self.wrapped = transform

    def forward(self, *inputs):
        # Separate source inputs from reference images
        source_inputs = []
        ref_entries = []  # (original_position, tensor)
        for i, inp in enumerate(inputs):
            if isinstance(inp, ReferenceImage):
                ref_entries.append((i, inp))
            else:
                source_inputs.append(inp)

        # Apply wrapped transform only to source inputs
        if len(source_inputs) == 1:
            result = self.wrapped(source_inputs[0])
        else:
            result = self.wrapped(*source_inputs)

        # Normalise to list
        if not isinstance(result, tuple):
            result = [result]
        else:
            result = list(result)

        # Re-insert reference images at their original positions
        for pos, ref in ref_entries:
            result.insert(pos, ref)

        if len(result) == 1:
            return result[0]
        return tuple(result)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(wrapped={self.wrapped})"


def wrap_for_color_transfer(transforms_list):
    """Wrap single-image-only transforms with ``SourceOnlyTransform``.

    Call this on the list of extra augmentation transforms when
    color transfer is active, so that auto-augment transforms
    (``RandAugment``, ``AutoAugment``, etc.) work alongside the
    two-image ``RandomColorTransfer`` pipeline.

    Args:
        transforms_list: List of transform instances.

    Returns:
        New list with problematic transforms wrapped.
    """
    return [
        SourceOnlyTransform(t) if isinstance(t, SINGLE_IMAGE_TRANSFORMS) else t
        for t in transforms_list
    ]


# ------------------------------------------------------------------
# RandomColorTransfer transform
# ------------------------------------------------------------------


class RandomColorTransfer(v2.Transform):
    """Randomly apply color transfer from a reference image.

    This transform is designed to work together with
    ``ColorTransferDataset`` which injects a ``ReferenceImage``
    into the sample tuple.  When a ``ReferenceImage`` is found
    among the inputs the transform uses it as the style reference
    and applies color transfer to every regular image tensor in
    the sample (with probability *p*).

    Args:
        color_space: Color space the match is performed in. Any of the
            thirteen supported spaces; ``'rgb'`` is the published default and
            the cheapest, since it needs no conversion.
        method: Statistical matching method, one of ``'mean_std'`` (the
            published default), ``'histogram'`` or ``'ehm'``.
        channels: Channel indices to match. Default ``[0, 1, 2]``.
        p: Probability of applying the transform per sample. The paper uses
            ``0.3``. Default ``0.5``.

    Example::

        RandomColorTransfer(color_space='rgb', method='mean_std', p=0.3)
    """

    def __init__(
        self,
        color_space: str = "rgb",
        method: str = "mean_std",
        channels: list[int] | None = None,
        p: float = 0.5,
    ):
        super().__init__()

        if color_space not in COLOR_SPACE_TRANSFER_FUNCTIONS:
            raise ValueError(
                f"Invalid color_space '{color_space}'. "
                f"Must be one of: "
                f"{list(COLOR_SPACE_TRANSFER_FUNCTIONS.keys())}"
            )
        if method not in MATCHING_METHODS:
            raise ValueError(
                f"Invalid method '{method}'. Must be one of: {sorted(MATCHING_METHODS)}."
            )
        if not 0 <= p <= 1:
            raise ValueError(f"Probability p must be between 0 and 1, got {p}")

        self.color_space = color_space
        self.method = method
        self.channels = channels if channels is not None else [0, 1, 2]
        self.p = p
        self.transfer_fn = COLOR_SPACE_TRANSFER_FUNCTIONS[color_space]

    # ---- v2.Transform hooks ------------------------------------

    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Decide whether to apply and locate the reference image."""
        apply_transform = (torch.rand(1) < self.p).item()

        reference_image = None
        for inp in flat_inputs:
            if isinstance(inp, ReferenceImage):
                reference_image = inp
                break

        return {
            "apply_transform": apply_transform,
            "reference_image": reference_image,
        }

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Apply color transfer to regular image tensors only."""
        if not params["apply_transform"] or params["reference_image"] is None:
            return inpt

        # Never modify the reference image itself
        if isinstance(inpt, ReferenceImage):
            return inpt

        # Only transform image-like tensors
        if isinstance(inpt, (torch.Tensor, tv_tensors.Image)):
            reference_img = params["reference_image"]
            transformed = self.transfer_fn(
                source=inpt,
                reference=reference_img,
                channels=self.channels,
                method=self.method,
            )
            return transformed

        # Labels, bboxes, etc. pass through unchanged
        return inpt

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"color_space={self.color_space!r}, "
            f"method={self.method!r}, "
            f"channels={self.channels}, "
            f"p={self.p})"
        )
