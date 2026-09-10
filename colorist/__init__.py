"""
xAILab Bamberg
University of Bamberg

@description:
Colorist - statistical color matching as a training-time data augmentation for
domain generalization in medical image classification.

The published method applies a global, per-channel mean/standard-deviation
match in the native RGB space:

    x' = (x - mu_content) * (sigma_style / (sigma_content + eps)) + mu_style

Because this is a per-pixel affine map, it preserves the spatial anatomical
layout exactly, which is what makes it a safe augmentation for clinical images.

The package supports:
- PIL images, numpy arrays and torch tensors, single or batched, with
  broadcasting between a single image and a batch.
- Thirteen color spaces (rgb, lab, hed, hsd, hsi, hsv, lch, luv, ycbcr, ydbdr,
  yiq, ypbpr, yuv), evaluated in the color-space study.
- Three statistical matching methods: 'mean_std' (published default),
  'histogram' and 'ehm' (exact histogram matching), the two comparison
  baselines.
- Torchvision v2 transforms and dataset wrappers for use in a dataloader.

The API has exactly two axes, color space and matching method, and its
defaults are the published configuration:

    from colorist import transfer_rgb, RandomColorTransfer

    stylized = transfer_rgb(content, style)                 # rgb + mean_std
    aug = RandomColorTransfer(color_space="rgb", method="mean_std", p=0.3)

The DenseNet121 classifiers trained with the published configuration are on
the HuggingFace Hub and load through ``load_pretrained_classifier``, which
needs the optional ``[weights]`` extra. The transform itself has no parameters,
so there are no weights for it.

Exploratory variants that did not improve on the global match (regional
transfer, optimal transport, clustering, wavelet decomposition) are not part
of this package.
"""

from colorist._factory import (
    create_color_transfer,
    list_color_spaces,
    list_pretrained_datasets,
    load_pretrained_classifier,
    pretrained_repo_id,
)
from colorist._matching import (
    apply_matching,
    match_ehm,
    match_histogram,
    match_mean_std,
)
from colorist.datasets import ColorTransferDataset
from colorist.transfer_hed import transfer_hed
from colorist.transfer_hsd import transfer_hsd
from colorist.transfer_hsi import transfer_hsi
from colorist.transfer_hsv import transfer_hsv
from colorist.transfer_lab import transfer_lab
from colorist.transfer_lch import transfer_lch
from colorist.transfer_luv import transfer_luv
from colorist.transfer_rgb import transfer_rgb
from colorist.transfer_ycbcr import transfer_ycbcr
from colorist.transfer_ydbdr import transfer_ydbdr
from colorist.transfer_yiq import transfer_yiq
from colorist.transfer_ypbpr import transfer_ypbpr
from colorist.transfer_yuv import transfer_yuv
from colorist.transforms import (
    RandomColorTransfer,
    ReferenceImage,
    SourceOnlyTransform,
    wrap_for_color_transfer,
)

__all__ = [
    # Transfer functions, one per color space
    "transfer_rgb",
    "transfer_hed",
    "transfer_hsd",
    "transfer_hsi",
    "transfer_hsv",
    "transfer_lab",
    "transfer_lch",
    "transfer_luv",
    "transfer_yuv",
    "transfer_ycbcr",
    "transfer_yiq",
    "transfer_ypbpr",
    "transfer_ydbdr",
    # Factory
    "create_color_transfer",
    "list_color_spaces",
    # Published DenseNet121 classifiers, via the optional [weights] extra
    "load_pretrained_classifier",
    "list_pretrained_datasets",
    "pretrained_repo_id",
    # Statistical matching primitives
    "match_mean_std",
    "match_histogram",
    "match_ehm",
    # Matching dispatcher
    "apply_matching",
    # Transforms
    "RandomColorTransfer",
    "ReferenceImage",
    "SourceOnlyTransform",
    "wrap_for_color_transfer",
    # Datasets
    "ColorTransferDataset",
]

__version__ = "1.0.1"
