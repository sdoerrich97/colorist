"""
xAILab Bamberg
University of Bamberg

@description:
Utility functions for colorist_v2 with support for PIL, numpy, and torch tensors.
"""

from typing import Any

import numpy as np
import torch
from PIL import Image

try:
    from torchvision import tv_tensors  # noqa: F401  (availability probe)

    HAS_TV_TENSORS = True
except ImportError:
    HAS_TV_TENSORS = False


def detect_input_type(img: Any) -> str:
    """
    Detect the type of input image.

    Args:
        img: Input image (PIL Image, numpy array, torch tensor, or tv_tensor)

    Returns:
        String indicating type: 'pil', 'numpy', or 'torch'
    """
    if isinstance(img, Image.Image):
        return "pil"
    elif isinstance(img, np.ndarray):
        return "numpy"
    elif isinstance(img, torch.Tensor):
        # tv_tensors are also torch.Tensor, so this covers both
        return "torch"
    else:
        raise TypeError(
            f"Unsupported input type: {type(img)}. Must be PIL Image, numpy array, or torch tensor."
        )


def is_batch(img: Any) -> bool:
    """
    Check if input is a batch (4D array/tensor or list).

    Args:
        img: Input image or batch

    Returns:
        True if input is a batch, False otherwise
    """
    if isinstance(img, list):
        return True
    elif isinstance(img, (np.ndarray, torch.Tensor)):
        return img.ndim == 4
    return False


def pil_to_numpy(img: Image.Image) -> np.ndarray:
    """
    Convert PIL Image to numpy array in [0, 255] range.

    Args:
        img: PIL Image

    Returns:
        Numpy array of shape [H, W, C] in uint8 format
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img, dtype=np.uint8)


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """
    Convert numpy array to PIL Image.

    Args:
        arr: Numpy array of shape [H, W, C]

    Returns:
        PIL Image
    """
    # Ensure values are in [0, 255] range and uint8 type
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def detect_value_range(arr: np.ndarray) -> str:
    """
    Detect if array values are in [0, 1] or [0, 255] range.

    Args:
        arr: Numpy array

    Returns:
        '0-1' or '0-255'
    """
    max_val = arr.max()
    if max_val <= 1.0:
        return "0-1"
    else:
        return "0-255"


def torch_to_numpy(tensor: torch.Tensor) -> tuple[np.ndarray, str]:
    """
    Convert torch tensor to numpy array.
    Handles both [C, H, W] and [H, W, C] formats, converts to [H, W, C].
    Preserves value range but returns it in float64 for processing.

    Args:
        tensor: Torch tensor

    Returns:
        Tuple of (numpy array of shape [H, W, C] in float64, original value range)
    """
    # Move to CPU and detach
    arr = tensor.detach().cpu().numpy()

    # If tensor is in [C, H, W] format, convert to [H, W, C]
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = arr.transpose(1, 2, 0)

    # Detect value range
    value_range = detect_value_range(arr)

    # Return as float64 for processing
    return arr.astype(np.float64), value_range


def numpy_to_torch(
    arr: np.ndarray, original_format: str = "CHW", target_range: str = "0-1"
) -> torch.Tensor:
    """
    Convert numpy array to torch tensor.
    Assumes input arr is in [0, 1] range (as returned by transfer functions).

    Args:
        arr: Numpy array of shape [H, W, C] in [0, 1] range
        original_format: Format to return ('CHW' or 'HWC')
        target_range: Target value range ('0-1' or '0-255')

    Returns:
        Torch tensor in float32
    """
    # Convert to float and scale to target range
    if target_range == "0-1":
        arr = np.clip(arr, 0, 1).astype(np.float32)
    else:  # '0-255'
        arr = np.clip(arr * 255.0, 0, 255).astype(np.float32)

    # Convert to tensor
    tensor = torch.from_numpy(arr)

    # If CHW format is requested, transpose
    if original_format == "CHW":
        tensor = tensor.permute(2, 0, 1)

    return tensor


def to_numpy_single(img: Image.Image | np.ndarray | torch.Tensor) -> tuple[np.ndarray, str]:
    """
    Convert a single image of any type to numpy array [H, W, C] as float64.
    Preserves the original value range.

    Args:
        img: Input image

    Returns:
        Tuple of (numpy array [H, W, C] float64, original value range)
    """
    detect_input_type(img)  # raises TypeError for anything unsupported

    if isinstance(img, Image.Image):
        return pil_to_numpy(img).astype(np.float64), "0-255"
    if isinstance(img, np.ndarray):
        arr = img.astype(np.float64)
        return arr, detect_value_range(arr)
    return torch_to_numpy(img)


def to_numpy_batch(imgs: list | np.ndarray | torch.Tensor) -> tuple[list[np.ndarray], str]:
    """
    Convert a batch of images to list of numpy arrays.
    Preserves the original value range.

    Args:
        imgs: Batch of images (list, 4D numpy array [B, H, W, C], or 4D tensor [B, C, H, W])

    Returns:
        Tuple of (list of numpy arrays each [H, W, C] float64, original value range)
    """
    if isinstance(imgs, list):
        results = []
        value_ranges = []
        for img in imgs:
            arr, vr = to_numpy_single(img)
            results.append(arr)
            value_ranges.append(vr)
        # Use the most common value range
        value_range = max(set(value_ranges), key=value_ranges.count)
        return results, value_range
    elif isinstance(imgs, np.ndarray):
        # 4D numpy array [B, H, W, C]
        value_range = detect_value_range(imgs)
        results = []
        for i in range(imgs.shape[0]):
            arr = imgs[i].astype(np.float64)
            results.append(arr)
        return results, value_range
    elif isinstance(imgs, torch.Tensor):
        # 4D tensor [B, C, H, W] or [B, H, W, C]
        results = []
        value_ranges = []
        for i in range(imgs.shape[0]):
            arr, vr = torch_to_numpy(imgs[i])
            results.append(arr)
            value_ranges.append(vr)
        # Use the most common value range
        value_range = max(set(value_ranges), key=value_ranges.count)
        return results, value_range


def ensure_01_range(arr: np.ndarray, current_range: str, warn: bool = True) -> np.ndarray:
    """
    Ensure array is in [0, 1] range, with optional warning if scaling is needed.

    Args:
        arr: Numpy array
        current_range: Current value range ('0-1' or '0-255')
        warn: Whether to issue a warning if scaling is needed

    Returns:
        Array in [0, 1] range
    """
    if current_range == "0-255":
        if warn:
            import warnings

            warnings.warn(
                "The color space conversion expects input value range to be within [0, 1]. "
                "However values outside of that range were detected. "
                "Thus, results might differ from expected values.",
                UserWarning,
                stacklevel=2,
            )
        return arr / 255.0
    return arr


def from_numpy_to_original_format(
    arr: np.ndarray,
    original_type: str,
    original_format: str | None = None,
    original_range: str = "0-255",
) -> Image.Image | np.ndarray | torch.Tensor:
    """
    Convert numpy array back to original format.
    Assumes arr is in [0, 1] range after processing.

    Args:
        arr: Numpy array [H, W, C] in [0, 1] range
        original_type: Type to convert to ('pil', 'numpy', or 'torch')
        original_format: For torch tensors, 'CHW' or 'HWC'
        original_range: Original value range ('0-1' or '0-255')

    Returns:
        Converted image in original format and range
    """
    if original_type == "pil":
        # PIL expects [0, 255] uint8
        arr_255 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return numpy_to_pil(arr_255)
    elif original_type == "numpy":
        if original_range == "0-1":
            return arr.astype(np.float32)
        else:
            return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    elif original_type == "torch":
        return numpy_to_torch(arr, original_format or "CHW", original_range)
    raise ValueError(
        f"Unknown original_type: {original_type!r}. Expected 'pil', 'numpy' or 'torch'."
    )


def from_numpy_batch_to_original_format(
    arrs: list[np.ndarray],
    original_type: str,
    original_format: str | None = None,
    was_list: bool = True,
    original_range: str = "0-255",
) -> list | np.ndarray | torch.Tensor:
    """
    Convert list of numpy arrays back to original batch format.
    Assumes arrs are in [0, 1] range after processing.

    Args:
        arrs: List of numpy arrays in [0, 1] range
        original_type: Type to convert to ('pil', 'numpy', or 'torch')
        original_format: For torch tensors, 'CHW' or 'HWC'
        was_list: Whether original input was a list
        original_range: Original value range ('0-1' or '0-255')

    Returns:
        Batch in original format and range
    """
    if original_type == "pil" or was_list:
        # Return as list
        return [
            from_numpy_to_original_format(arr, original_type, original_format, original_range)
            for arr in arrs
        ]
    elif original_type == "numpy":
        # Stack into 4D array [B, H, W, C]
        stacked = np.stack(arrs, axis=0)
        if original_range == "0-1":
            return stacked.astype(np.float32)
        else:
            return np.clip(stacked * 255.0, 0, 255).astype(np.uint8)
    elif original_type == "torch":
        # Convert each to tensor and stack
        tensors = [numpy_to_torch(arr, original_format or "CHW", original_range) for arr in arrs]
        return torch.stack(tensors, dim=0)
    raise ValueError(
        f"Unknown original_type: {original_type!r}. Expected 'pil', 'numpy' or 'torch'."
    )


def detect_torch_format(tensor: torch.Tensor) -> str:
    """
    Detect if torch tensor is in CHW or HWC format.

    Args:
        tensor: Torch tensor (3D)

    Returns:
        'CHW' or 'HWC'
    """
    if tensor.ndim == 3 and tensor.shape[0] == 3:
        return "CHW"
    return "HWC"


def prepare_input(source, reference):
    """
    Prepare source and reference inputs for color transfer.
    Returns normalized inputs and metadata needed to convert back.

    Args:
        source: Source image(s) - single or batch
        reference: Reference image(s) - single or batch

    Returns:
        Tuple of (source_list, reference_list, metadata)
        where source_list and reference_list are lists of numpy arrays,
        and metadata contains information to convert back to original format
    """
    # Detect types and formats
    source_is_batch = is_batch(source)
    reference_is_batch = is_batch(reference)

    if not source_is_batch:
        source_type = detect_input_type(source)
        source_format = detect_torch_format(source) if source_type == "torch" else None
        source_was_list = False
    else:
        if isinstance(source, list):
            source_type = detect_input_type(source[0])
            source_format = detect_torch_format(source[0]) if source_type == "torch" else None
            source_was_list = True
        else:
            source_type = "torch" if isinstance(source, torch.Tensor) else "numpy"
            if source_type == "torch":
                source_format = "CHW" if source.shape[1] == 3 else "HWC"
            else:
                source_format = None
            source_was_list = False

    if not reference_is_batch:
        reference_type = detect_input_type(reference)
        reference_format = detect_torch_format(reference) if reference_type == "torch" else None
        reference_was_list = False
    else:
        if isinstance(reference, list):
            reference_type = detect_input_type(reference[0])
            reference_format = (
                detect_torch_format(reference[0]) if reference_type == "torch" else None
            )
            reference_was_list = True
        else:
            reference_type = "torch" if isinstance(reference, torch.Tensor) else "numpy"
            if reference_type == "torch":
                reference_format = "CHW" if reference.shape[1] == 3 else "HWC"
            else:
                reference_format = None
            reference_was_list = False

    # Convert to numpy and track value ranges
    if source_is_batch:
        source_list, source_range = to_numpy_batch(source)
    else:
        arr, source_range = to_numpy_single(source)
        source_list = [arr]

    if reference_is_batch:
        reference_list, reference_range = to_numpy_batch(reference)
    else:
        arr, reference_range = to_numpy_single(reference)
        reference_list = [arr]

    # Store metadata for conversion back
    metadata = {
        "source_is_batch": source_is_batch,
        "reference_is_batch": reference_is_batch,
        "source_type": source_type,
        "reference_type": reference_type,
        "source_format": source_format,
        "reference_format": reference_format,
        "source_was_list": source_was_list,
        "reference_was_list": reference_was_list,
        "source_range": source_range,
        "reference_range": reference_range,
    }

    return source_list, reference_list, metadata


def finalize_output(results: list[np.ndarray], metadata: dict):
    """
    Convert results back to the appropriate format based on source input type.

    Args:
        results: List of numpy arrays with results
        metadata: Metadata from prepare_input

    Returns:
        Results in the same format as source input
    """
    # Determine output format based on source
    if not metadata["source_is_batch"]:
        # Single output
        return from_numpy_to_original_format(
            results[0], metadata["source_type"], metadata["source_format"], metadata["source_range"]
        )
    else:
        # Batch output
        return from_numpy_batch_to_original_format(
            results,
            metadata["source_type"],
            metadata["source_format"],
            metadata["source_was_list"],
            metadata["source_range"],
        )
