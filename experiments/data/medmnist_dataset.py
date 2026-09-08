"""
xAILab Bamberg
University of Bamberg

@description:
Dataset class for MedMNIST+ datasets (12 2D datasets with 224x224 images).

@references:
- Paper:
    - MedMNIST: Yang, Jiancheng and Shi, Rui and Ni, Bingbing. "MedMNIST Classification
        Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis".
        IEEE 18th International Symposium on Biomedical Imaging (ISBI). 2021.
    - MedMNISTv2: Yang, Jiancheng, et al. "MedMNIST v2-A large-scale lightweight
        benchmark for 2D and 3D biomedical image classification." Scientific Data, 2023.
- Project Page: https://medmnist.com/
- Data: https://doi.org/10.5281/zenodo.10519652
- Code: https://github.com/MedMNIST/MedMNIST
"""

import torch
import random
from torch.utils.data import Subset
from torchvision.datasets.vision import VisionDataset
from typing import Any, Callable, Optional, Tuple
import medmnist
from medmnist import INFO


# List of all 2D MedMNIST datasets
MEDMNIST_2D_DATASETS = [
    "pathmnist",       # Colon Pathology
    "chestmnist",      # Chest X-Ray
    "dermamnist",      # Dermatoscopy
    "octmnist",        # Retinal OCT
    "pneumoniamnist",  # Chest X-Ray Pneumonia
    "retinamnist",     # Fundus Photography
    "breastmnist",     # Breast Ultrasound
    "bloodmnist",      # Blood Cell Microscopy
    "tissuemnist",     # Kidney Cortex Microscopy
    "organamnist",     # Abdominal CT
    "organcmnist",     # Abdominal CT
    "organsmnist",     # Abdominal CT
]


class MedMNIST(VisionDataset):
    """
    Dataset class for MedMNIST+ datasets.
    """

    def __init__(
        self,
        root_dir: str,
        dataset_name: str,
        split: str = "train",
        size: int = 224,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        use_subset: bool = False,
        subset_size: Optional[int] = None,
        subset_seed: Optional[int] = None,
        download: bool = True
    ) -> None:
        """
        Initialize the MedMNIST dataset.

        Args:
            root_dir (str): Root directory of the dataset.
            dataset_name (str): Name of the specific MedMNIST dataset
                (e.g., 'pathmnist', 'chestmnist').
            split (str): Split of the dataset ('train', 'val', 'test').
                Defaults to 'train'.
            size (int): Image size (28, 64, 128, or 224). Defaults to 224.
            transform (callable, optional): Transformations to apply to the images.
                Defaults to None.
            target_transform (callable, optional): Transformations to apply
                to the targets. Defaults to None.
            use_subset (bool): Whether to use only a subset of the dataset.
                Defaults to False.
            subset_size (int, optional): Number of samples to use if use_subset
                is True. Defaults to None.
            subset_seed (int, optional): Random seed for subset selection.
                Defaults to None.
            download (bool): Whether to download the dataset if not found.
                Defaults to True.
        """
        super(MedMNIST, self).__init__(root_dir, transform=transform,
                                       target_transform=target_transform)

        # Validate dataset name
        if dataset_name.lower() not in MEDMNIST_2D_DATASETS:
            raise ValueError(
                f"Dataset '{dataset_name}' is not supported. "
                f"Available 2D datasets: {', '.join(MEDMNIST_2D_DATASETS)}"
            )

        # Validate size
        if size not in [28, 64, 128, 224]:
            raise ValueError(f"Size must be one of [28, 64, 128, 224], got {size}")

        # Validate split
        if split not in ["train", "val", "test"]:
            raise ValueError(f"Split must be one of ['train', 'val', 'test'], "
                             f"got '{split}'")

        self.dataset_name = dataset_name.lower()
        self.split = split
        self.size = size
        self.transform = transform
        self.target_transform = target_transform

        # Get dataset info
        self.info = INFO[self.dataset_name]

        # Dynamically load the dataset class
        DataClass = getattr(medmnist, self.info['python_class'])

        # Load the dataset
        self.dataset = DataClass(
            split=split,
            transform=None,  # We'll apply transforms in __getitem__
            as_rgb=True,
            download=download,
            root=root_dir,
            size=size
        )

        print(f"Loaded MedMNIST dataset: {self.dataset_name}")
        print(f"  Split: {split}, Size: {size}x{size}")
        print(f"  Number of samples: {len(self.dataset)}")
        print(f"  Number of classes: {self.info['n_channels']} channels, "
              f"{len(self.info['label'])} classes")
        print(f"  Task: {self.info['task']}")

        # Apply subsetting if requested
        if use_subset and subset_size is not None:
            self._apply_subset(subset_size, subset_seed)

    def _apply_subset(self, subset_size: int,
                      subset_seed: Optional[int] = None) -> None:
        """
        Apply subsetting to the dataset.

        Args:
            subset_size (int): Number of samples to use for the subset.
            subset_seed (int, optional): Random seed for subset selection.
                If None, uses default behavior.
        """
        dataset_size = len(self.dataset)
        seed = subset_seed if subset_seed is not None else 42
        random.seed(seed)
        torch.manual_seed(seed)

        if subset_size >= dataset_size:
            # Calculate how many times to repeat the dataset
            repeats = (subset_size + dataset_size - 1) // dataset_size
            print(f"Warning: Requested subset size ({subset_size}) is >= dataset size "
                  f"({dataset_size}). Repeating dataset {repeats}x to fulfill "
                  f"requirements.")

            # Create repeated indices with shuffling between repeats
            all_indices = []
            for _ in range(repeats):
                indices = list(range(dataset_size))
                random.shuffle(indices)
                all_indices.extend(indices)

            # Trim to exact subset size
            indices = all_indices[:subset_size]
            self.dataset = Subset(self.dataset, indices)
            print(f"Applied subset: using {subset_size} samples (repeated from "
                  f"{dataset_size} originals, seed: {subset_seed})")
            return

        # Set seed if provided
        if subset_seed is not None:
            random.seed(subset_seed)
            torch.manual_seed(subset_seed)

        # Create random subset
        indices = random.sample(range(dataset_size), subset_size)
        self.dataset = Subset(self.dataset, indices)

        print(f"Applied subset: using {subset_size}/{dataset_size} samples "
              f"(seed: {subset_seed})")

    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[Any, Any]:
        """
        Get a sample from the dataset.

        Args:
            idx (int): Index of the sample.

        Returns:
            tuple: (image, target) where target is the label.
        """
        # Get image and label from the underlying dataset
        image, label = self.dataset[idx]

        # Apply transforms if provided
        if self.transform is not None:
            image = self.transform(image)

        if self.target_transform is not None:
            label = self.target_transform(label)

        return image, label

    @property
    def dataset_info(self):
        """Get information about the dataset."""
        return self.info


def get_medmnist_dataset_names() -> list:
    """
    Get list of all available 2D MedMNIST dataset names.

    Returns:
        list: List of dataset names.
    """
    return MEDMNIST_2D_DATASETS.copy()


def get_medmnist_info(dataset_name: str) -> dict:
    """
    Get information about a specific MedMNIST dataset.

    Args:
        dataset_name (str): Name of the dataset.

    Returns:
        dict: Information dictionary containing task, n_channels, n_samples, etc.
    """
    if dataset_name.lower() not in MEDMNIST_2D_DATASETS:
        raise ValueError(
            f"Dataset '{dataset_name}' is not supported. "
            f"Available datasets: {', '.join(MEDMNIST_2D_DATASETS)}"
        )

    return INFO[dataset_name.lower()]
