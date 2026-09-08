"""
xAILab Bamberg
University of Bamberg

@description:
Dataset factory.
"""

# Import packages
import os
from collections.abc import Callable

from torchvision.datasets.vision import VisionDataset

from experiments.data.bone_marrow_smears_and_peripheral_blood import (
    BoneMarrowSmearsAndPeripheralBlood,
)

# Import own scripts
from experiments.data.camelyon import Camelyon17WILDS
from experiments.data.ddi import DDI
from experiments.data.epistr import EpitheliumStroma
from experiments.data.fitzpatrick import Fitzpatrick17k
from experiments.data.imagefolder import ImageFolder
from experiments.data.medmnist_dataset import MEDMNIST_2D_DATASETS, MedMNIST
from experiments.data.mscoco import MSCOCO
from experiments.data.peripheral_blood import PeripheralBlood
from experiments.data.retina import Retina


class CustomDataset(VisionDataset):
    def __init__(
        self,
        dataset_name: str,
        data_path: str,
        split: str = "train",
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        **kwargs,
    ):
        # Extract subset parameters
        use_subset = kwargs.get("use_subset", False)
        subset_size = kwargs.get("subset_size", None)
        subset_seed = kwargs.get("subset_seed", None)

        # Load the dataset
        if dataset_name.lower() == "mscoco":
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, dataset_name)

            # Load the data with the default dataset splits
            self.dataset = MSCOCO(
                root=root_dir,
                split=split,
                transform=transform,
                target_transform=target_transform,
                download=True,
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif dataset_name.lower() == "camelyon17wilds":
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, dataset_name)

            # Load the data with the default dataset splits
            self.dataset = Camelyon17WILDS(
                root_dir=root_dir,
                split=split,
                transform=transform,
                target_transform=target_transform,
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif dataset_name.lower() == "epistr":
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, dataset_name)

            # Load the data with dataset splits across datasets (NKI, VGH, IHC)
            # Train: NKI / Val: VGH / Test: IHC
            self.dataset = EpitheliumStroma(
                root_dir=root_dir,
                split=split,
                transform=transform,
                target_transform=target_transform,
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif dataset_name.lower() == "peripheral_blood":
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, dataset_name)

            # Load the Peripheral Blood dataset
            # Train: Matek19 (80%) + Acevedo20 (80%)
            # Val: Matek19 (20%) + Acevedo20 (20%)
            # Test: MLL23
            self.dataset = PeripheralBlood(
                root_dir=root_dir,
                split=split,
                transform=transform,
                target_transform=target_transform,
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif dataset_name.lower() == "bone_marrow_smears_and_peripheral_blood":
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, dataset_name)

            # Load the Bone Marrow Smears and Peripheral Blood dataset
            # Train: BMC
            # Val: Matek19
            # Test: MLL23
            self.dataset = BoneMarrowSmearsAndPeripheralBlood(
                root_dir=root_dir,
                split=split,
                transform=transform,
                target_transform=target_transform,
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif "fitzpatrick17k" in dataset_name.lower():
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, "fitzpatrick17k")

            # Load the data with dataset splits across skin tones (1,2,3,4,5,6)
            # Default: Train: 1,2 / Val: 3,4 / Test: 5,6
            self.dataset = Fitzpatrick17k(
                root_dir=root_dir,
                split=split,
                transform=transform,
                target_transform=target_transform,
                train_categories=kwargs.get("train_categories", (1, 2)),
                val_categories=kwargs.get("val_categories", (3, 4)),
                test_categories=kwargs.get("test_categories", (5, 6)),
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif "ddi" in dataset_name.lower():
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, "ddi")

            # Load the data with dataset splits across skin tones (12,34,56)
            # Default: Train: 12 / Val: 34 / Test: 56
            self.dataset = DDI(
                root_dir=root_dir,
                split=split,
                transform=transform,
                target_transform=target_transform,
                train_categories=kwargs.get("train_categories", (12,)),
                val_categories=kwargs.get("val_categories", (34,)),
                test_categories=kwargs.get("test_categories", (56,)),
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif dataset_name.lower() == "retina":
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, dataset_name)

            # Load the Retina dataset
            # Train: APTOS + DeepDR / Val: IDRiD / Test: MESSIDOR-2
            self.dataset = Retina(
                root_dir=root_dir,
                split=split,
                transform=transform,
                target_transform=target_transform,
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif dataset_name.lower() == "imagefolder":
            # Load images from a specified folder path
            # data_path should be the direct path to the image folder
            self.dataset = ImageFolder(
                root=root_dir,
                transform=transform,
                target_transform=target_transform,
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
            )

        elif dataset_name.lower() in MEDMNIST_2D_DATASETS:
            # Create the root directory to the data if it does not exist
            root_dir = create_dataset_directory(data_path, "medmnist")

            # Load the MedMNIST dataset with default 224x224 size
            size = kwargs.get("size", 224)  # Default to 224x224
            self.dataset = MedMNIST(
                root_dir=root_dir,
                dataset_name=dataset_name,
                split=split,
                size=size,
                transform=transform,
                target_transform=target_transform,
                use_subset=use_subset,
                subset_size=subset_size,
                subset_seed=subset_seed,
                download=True,
            )

        else:
            raise ValueError(f"Dataset {dataset_name} is not supported.")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def create_dataset_directory(data_path: str, dataset_name: str) -> str:
    """
    Create a directory for the dataset.

    Args:
        data_path (str): Path to store/load the dataset.
        dataset_name (str): Name of the dataset.

    Returns:
        str: Path to the dataset directory.

    Raises:
        FileNotFoundError: If the dataset directory is absent and cannot be
            created, which on a cluster almost always means the dataset was
            never transferred.
    """
    root_dir = os.path.join(data_path, dataset_name)

    if os.path.isdir(root_dir):
        return root_dir

    # exist_ok=True makes this idempotent and race-safe under multi-GPU (DDP),
    # where several ranks may call it concurrently.
    try:
        os.makedirs(root_dir, exist_ok=True)
    except OSError as exc:
        # The data mount is bound read-only in the job scripts, so a missing
        # dataset surfaces here as EROFS rather than "not found". Say what
        # actually went wrong: os.makedirs(exist_ok=True) only raises when the
        # directory does not already exist, so reaching this point means the
        # dataset is absent, not that the mount is at fault.
        raise FileNotFoundError(
            f"Dataset directory not found and could not be created: {root_dir}\n"
            f"  dataset:   {dataset_name}\n"
            f"  data_path: {data_path}\n"
            f"  cause:     {exc}\n"
            f"The data mount is read-only, so this means '{dataset_name}' was "
            f"never copied to {data_path}. Transfer it and resubmit."
        ) from exc

    return root_dir


def create_dataset(
    dataset_name: str,
    data_path: str,
    split: str = "train",
    transform: Callable | None = None,
    target_transform: Callable | None = None,
    **kwargs,
) -> CustomDataset:
    """
    Create a dataset with specified split using the CustomDataset class.

    Args:
        dataset_name (str): Name of the dataset.
        data_path (str): Path to store/load the dataset.
        split (str): Which split to load ('train', 'val', 'test').
        transform (callable, optional): A function/transform to apply to the data.
        target_transform (callable, optional): A function/transform to apply
            to the target.
        kwargs: Additional keyword arguments for the dataset.

    Returns:
        dataset: The requested dataset split or all splits as a dictionary.
    """

    return CustomDataset(dataset_name, data_path, split, transform, target_transform, **kwargs)
