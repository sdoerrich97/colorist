"""Sample images for the example notebooks.

Colorist matches the colour statistics of one image onto another, so every
example needs a *content* image and a *style* image. This helper resolves them
in three steps, so the notebooks run whether or not you already have the data:

1. A local MedMNIST ``.npz`` if you have one (fastest, no download).
2. The ``medmnist`` package, which downloads on first use
   (``pip install medmnist``).
3. Synthetic stand-ins, so a notebook still executes end to end offline. These
   are clearly not medical images and are only a fallback.

Only PathMNIST (colorectal histology) and BloodMNIST (peripheral blood
smears) are used. Both are redistributed under CC BY 4.0.

    Kather, J.N. et al. Predicting survival from colorectal cancer histology
    slides using deep learning. PLOS Medicine 16(1), 2019.

    Acevedo, A. et al. A dataset of microscopic peripheral blood cell images
    for development of automatic recognition systems. Data in Brief 30, 2020.

    Yang, J. et al. MedMNIST v2: A large-scale lightweight benchmark for 2D
    and 3D biomedical image classification. Scientific Data 10, 2023.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

#: Where a local MedMNIST download lives. Override with MEDMNIST_ROOT.
DEFAULT_ROOT = Path(os.environ.get("MEDMNIST_ROOT", "/data/local/colorist/data/medmnist"))

#: Both CC BY 4.0. Do not add DermaMNIST here: HAM10000 is CC BY-NC.
DATASETS = {
    "pathmnist": "colorectal histology",
    "bloodmnist": "peripheral blood smear",
}


def _from_local_npz(name: str, root: Path) -> np.ndarray | None:
    for candidate in (root / f"{name}_224.npz", root / f"{name}.npz"):
        if candidate.is_file():
            with np.load(candidate) as handle:
                return handle["train_images"]
    return None


def _from_medmnist_package(name: str) -> np.ndarray | None:
    try:
        import medmnist
    except ImportError:
        return None
    info = medmnist.INFO[name]
    cls = getattr(medmnist, info["python_class"])
    return cls(split="train", download=True, size=224).imgs


def _synthetic(count: int, seed: int) -> np.ndarray:
    """Structured stand-ins, so the visual comparison still means something."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:224, 0:224]
    out = np.empty((count, 224, 224, 3), dtype=np.uint8)
    for i in range(count):
        freq = rng.uniform(0.02, 0.06)
        phase = rng.uniform(0, 2 * np.pi)
        base = 0.5 + 0.3 * np.sin(freq * x + phase) * np.cos(freq * y + phase)
        tint = rng.uniform(0.5, 1.0, size=3)
        out[i] = np.clip(base[..., None] * tint * 255, 0, 255).astype(np.uint8)
    return out


def load_images(name: str = "pathmnist", count: int = 4, seed: int = 265017005) -> np.ndarray:
    """Return ``count`` images as uint8 ``[N, 224, 224, 3]``.

    Args:
        name: One of ``DATASETS``.
        count: How many images to draw.
        seed: Seed for the random draw, so the notebooks are reproducible.

    Returns:
        A uint8 array of shape ``[count, 224, 224, 3]``.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Expected one of {sorted(DATASETS)}.")

    images = _from_local_npz(name, DEFAULT_ROOT)
    source = "local npz"
    if images is None:
        images = _from_medmnist_package(name)
        source = "medmnist package"
    if images is None:
        print(
            f"  [{name}] no data found; using synthetic stand-ins. "
            "Install `medmnist` or set MEDMNIST_ROOT for real images."
        )
        return _synthetic(count, seed)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(images), size=count, replace=False)
    print(f"  [{name}] {count} images from {source} ({DATASETS[name]})")
    return images[idx]


def to_float(images: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] to float64 [0, 1], which is what the transfer expects."""
    return images.astype(np.float64) / 255.0
