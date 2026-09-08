"""
xAILab Bamberg
University of Bamberg

@description:
Dataset wrapper for color transfer augmentation.

This module provides a ``ColorTransferDataset`` wrapper that
intelligently handles reference images for color transfer
augmentation together with ``RandomColorTransfer``.

How it works
------------
1. ``ColorTransferDataset`` wraps any dataset that returns
   ``(image, label)`` tuples (or just ``image``).
2. When the transform pipeline contains a ``RandomColorTransfer``,
   ``__getitem__`` draws a *random* reference image from the same
   dataset. The reference is wrapped in ``ReferenceImage`` so that
   downstream transforms can distinguish it from the source.
3. Both source and reference pass through the full transform
   pipeline (``ToImage``, ``ToDtype``, ``Resize``, ``Normalize``,
   etc. are applied to both).
4. ``RandomColorTransfer.transform()`` only modifies regular
   images (not ``ReferenceImage``), performing the color transfer.
5. After the pipeline finishes, ``ReferenceImage`` tensors are
   stripped from the output tuple so the batch collator sees
   exactly the same structure as the original dataset.

Because the color transfer happens inside ``__getitem__``, it is
executed by the DataLoader workers in parallel, which makes heavy
strategies like *regional* transfer practical for training.

Example
-------
::

    from colorist.datasets import ColorTransferDataset
    from colorist.transforms import RandomColorTransfer
    from torchvision.transforms import v2
    from torch.utils.data import DataLoader

    base_dataset = ...  # (image, label) dataset, transform=None
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        RandomColorTransfer(
            color_space='rgb', method='mean_std', p=0.3),
        v2.Normalize(mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225]),
    ])
    dataset = ColorTransferDataset(base_dataset, transform=transform)
    loader = DataLoader(dataset, batch_size=64, num_workers=8)
"""

import random
from collections.abc import Callable
from typing import Any

from torch.utils.data import Dataset
from torchvision.transforms.v2 import functional as tv_functional

from colorist.transforms import RandomColorTransfer, ReferenceImage


class ColorTransferDataset(Dataset):
    """Wrap any dataset so that ``RandomColorTransfer`` receives a
    random reference image from the same dataset.

    The wrapper is transparent: when the transform pipeline does
    **not** contain ``RandomColorTransfer``, behavior is identical
    to applying ``transform`` directly on the base dataset.

    Args:
        dataset: Base dataset.  Should be created with
            ``transform=None`` — all transforms are handled by
            this wrapper via the *transform* argument.
        transform: Transform pipeline (typically ``v2.Compose``).
    """

    def __init__(
        self,
        dataset: Dataset,
        transform: Callable | None = None,
    ):
        self.dataset = dataset
        self.transform = transform
        # torch's Dataset protocol does not declare __len__; every dataset this
        # wraps is a map-style one, which does.
        self.length = len(dataset)  # type: ignore[arg-type]

    def __len__(self) -> int:
        return self.length

    # ----------------------------------------------------------
    # Internal helpers
    # ----------------------------------------------------------

    def _has_color_transfer(self) -> bool:
        """Return True if the pipeline contains RandomColorTransfer."""
        if self.transform is None:
            return False
        if isinstance(self.transform, RandomColorTransfer):
            return True
        if hasattr(self.transform, "transforms"):
            for t in self.transform.transforms:
                if isinstance(t, RandomColorTransfer):
                    return True
        return False

    @staticmethod
    def _parse_sample(sample):
        """Split a dataset sample into (image, other_data)."""
        if isinstance(sample, tuple):
            return sample[0], sample[1:] if len(sample) > 1 else ()
        return sample, ()

    # ----------------------------------------------------------
    # __getitem__
    # ----------------------------------------------------------

    def __getitem__(self, index: int) -> Any:
        sample = self.dataset[index]
        img, other_data = self._parse_sample(sample)

        if self._has_color_transfer():
            # Draw a random reference (avoid same index)
            ref_index = random.randint(0, self.length - 1)
            while ref_index == index and self.length > 1:
                ref_index = random.randint(0, self.length - 1)

            ref_sample = self.dataset[ref_index]
            ref_img, _ = self._parse_sample(ref_sample)

            # Normalise BOTH images to tv_tensors before they enter the
            # pipeline. Two distinct failures make this necessary, and both are
            # silent:
            #
            # 1. ReferenceImage subclasses tv_tensors.Image, which wraps a
            #    numpy array verbatim rather than moving the channel axis, so a
            #    HWC array stayed HWC. Being already a tv_tensor, a later
            #    v2.ToImage() passed it through untouched, and the first
            #    channel-aware transform downstream then failed on a [H, W, C]
            #    reference (Normalize being the usual casualty).
            #
            # 2. torchvision v2 passes *pure* tensors through untransformed
            #    whenever any TVTensor is present in the sample. So a dataset
            #    yielding a plain torch tensor had its image skipped by the
            #    entire pipeline: still uint8, never normalised, no error.
            #
            # to_image accepts numpy, PIL and tensors alike and always returns
            # a channels-first tv_tensors.Image, which settles both.
            img = tv_functional.to_image(img)
            ref_img = ReferenceImage(tv_functional.to_image(ref_img))

            # Run the transform pipeline with source + reference only.
            # Labels / other non-image data are kept OUT of the pipeline
            # because v2.ToImage() converts numpy arrays (e.g. MedMNIST
            # labels of shape (1,)) into image tensors, which then get
            # resized and mistakenly treated as 1-channel images.
            if self.transform is not None:
                result = self.transform(img, ref_img)

                # Strip ReferenceImage from the output
                if isinstance(result, tuple):
                    filtered = [item for item in result if not isinstance(item, ReferenceImage)]
                    img = filtered[0] if len(filtered) == 1 else tuple(filtered)
                else:
                    img = result

            if other_data:
                return (img, *other_data)
            return img
        else:
            # No color transfer — plain passthrough
            # Same rationale: only pass images through the transform
            # pipeline to avoid numpy labels being converted to images.
            if self.transform is not None:
                img = self.transform(img)
            if other_data:
                return (img, *other_data)
            return img

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(dataset={self.dataset}, transform={self.transform})"
