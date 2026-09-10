"""
xAILab Bamberg
University of Bamberg

@description:
Factory for resolving a color space name to its transfer function.

Keeping the registry in one place means the experiment layer and any external
caller agree on which color spaces exist and how they are spelled.
"""

from __future__ import annotations

from collections.abc import Callable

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

# The thirteen color spaces evaluated in the color-space study. 'rgb' is the
# published default; 'lab' is the space used by the original Reinhard-style
# formulation this method revisits.
_COLOR_SPACES: dict[str, Callable[..., object]] = {
    "rgb": transfer_rgb,
    "lab": transfer_lab,
    "hed": transfer_hed,
    "hsd": transfer_hsd,
    "hsi": transfer_hsi,
    "hsv": transfer_hsv,
    "lch": transfer_lch,
    "luv": transfer_luv,
    "ycbcr": transfer_ycbcr,
    "ydbdr": transfer_ydbdr,
    "yiq": transfer_yiq,
    "ypbpr": transfer_ypbpr,
    "yuv": transfer_yuv,
}


def list_color_spaces() -> list[str]:
    """Return the names of all supported color spaces, sorted."""
    return sorted(_COLOR_SPACES)


# ---------------------------------------------------------------------------
# Pretrained classifiers
# ---------------------------------------------------------------------------
# Colorist is training-free and has no parameters of its own, so there are no
# weights for the transform. What is published are the DenseNet121 classifiers
# trained WITH it, one per dataset per seed, in the configuration the paper
# reports (rgb / direct / mean_std, p = 0.3).

#: HuggingFace owner and the naming scheme for the published checkpoints. One
#: repository per (dataset, seed), which is how the Hub indexes a model and how
#: every other project from this lab is laid out. A single repo holding all 57
#: under subfolders reads as one model on the Hub and cannot be grouped into a
#: Collection per variant.
PRETRAINED_OWNER = "sdoerrich97"
PRETRAINED_ARCHITECTURE = "densenet121"


def pretrained_repo_id(dataset: str, seed: int) -> str:
    """The HuggingFace repository holding one published checkpoint."""
    return f"{PRETRAINED_OWNER}/colorist_{PRETRAINED_ARCHITECTURE}_{dataset}_s{seed}"


#: The three seeds every result in the paper is averaged over.
PRETRAINED_SEEDS: tuple[int, ...] = (71397589, 133560673, 265017005)

#: Weights identifiers, i.e. the ``dataset`` argument of
#: :func:`load_pretrained_classifier`. Twelve MedMNIST+ tasks plus the seven
#: covariate-shift benchmarks.
PRETRAINED_DATASETS: tuple[str, ...] = (
    "bloodmnist",
    "bone_marrow_smears_and_peripheral_blood",
    "breastmnist",
    "camelyon17wilds",
    "chestmnist",
    "ddi",
    "dermamnist",
    "epistr",
    "fitzpatrick17k",
    "octmnist",
    "organamnist",
    "organcmnist",
    "organsmnist",
    "pathmnist",
    "peripheral_blood",
    "pneumoniamnist",
    "retina",
    "retinamnist",
    "tissuemnist",
)

_WEIGHTS_EXTRA_HINT = (
    "load_pretrained_classifier needs the optional 'weights' extra:\n"
    "    pip install \"colorist-aug[weights]\"\n"
    "It pulls in timm, huggingface-hub and safetensors, which the transform "
    "itself does not need."
)


def list_pretrained_datasets() -> list[str]:
    """Return the weights identifiers that have published checkpoints."""
    return list(PRETRAINED_DATASETS)


def load_pretrained_classifier(
    dataset: str,
    seed: int = PRETRAINED_SEEDS[0],
    *,
    repo_id: str | None = None,
    device: str = "cpu",
    cache_dir: str | None = None,
) -> tuple[object, dict]:
    """Load a published DenseNet121 classifier from the HuggingFace Hub.

    The architecture, class count and input normalization are read from the
    checkpoint's own ``config.json`` rather than from a table in this package,
    so a checkpoint stays self-describing if the zoo is ever extended.

    Args:
        dataset: Weights identifier, e.g. ``'camelyon17wilds'``. See
            :func:`list_pretrained_datasets`.
        seed: Which of the three training seeds to load.
        repo_id: Override the repository. Defaults to the published one for this
            (dataset, seed), see :func:`pretrained_repo_id`.
        device: Device to map the weights onto.
        cache_dir: Optional HuggingFace cache directory.

    Returns:
        ``(model, config)``. The model is in eval mode. The config carries at
        least ``architecture``, ``num_classes``, ``normalization`` and
        ``input_size``; use the normalization to preprocess inputs the way the
        classifier was trained.

    Raises:
        ValueError: If ``dataset`` or ``seed`` is not one that was published.
        ImportError: If the optional ``weights`` extra is not installed.
    """
    if dataset not in PRETRAINED_DATASETS:
        raise ValueError(
            f"No published checkpoint for {dataset!r}. "
            f"Expected one of {list_pretrained_datasets()}."
        )
    if seed not in PRETRAINED_SEEDS:
        raise ValueError(
            f"No published checkpoint for seed {seed}. "
            f"Expected one of {list(PRETRAINED_SEEDS)}."
        )

    # Imported here, not at module scope: the transform is the package's reason
    # to exist and must stay installable without the model stack.
    try:
        import json

        import timm
        import torch
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError(_WEIGHTS_EXTRA_HINT) from exc

    repo_id = repo_id or pretrained_repo_id(dataset, seed)
    config_path = hf_hub_download(repo_id=repo_id, filename="config.json", cache_dir=cache_dir)
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)

    model = timm.create_model(
        config["architecture"], pretrained=False, num_classes=config["num_classes"]
    )

    # safetensors first, .pth only as a fallback: torch.load on an untrusted
    # file executes pickle, and the zoo is a public download.
    try:
        weights_path = hf_hub_download(
            repo_id=repo_id, filename="model.safetensors", cache_dir=cache_dir
        )
        from safetensors.torch import load_file

        state_dict = load_file(weights_path, device=device)
    except Exception:
        weights_path = hf_hub_download(
            repo_id=repo_id, filename="model.pth", cache_dir=cache_dir
        )
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)

    # Strip a DDP/accelerate wrapper prefix if one survived the export.
    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, config


def create_color_transfer(color_space: str) -> Callable[..., object]:
    """Resolve a color space name to its transfer function.

    Args:
        color_space: Color space name, case-insensitive (e.g. 'rgb', 'lab').

    Returns:
        The matching ``transfer_<space>`` callable.

    Raises:
        ValueError: If the color space is not supported.
    """
    key = color_space.lower()
    if key not in _COLOR_SPACES:
        raise ValueError(
            f"Unknown color space: {color_space}. Expected one of {list_color_spaces()}."
        )
    return _COLOR_SPACES[key]
