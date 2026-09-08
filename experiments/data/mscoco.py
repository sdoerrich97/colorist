"""
xAILab Bamberg
University of Bamberg

@description:
Dataset class for the MS COCO dataset.
"""

import os
import zipfile
import requests
import random
from PIL import Image
from torchvision.datasets.vision import VisionDataset
from typing import Any, Callable, Optional, Tuple, List
from tqdm import tqdm

class MSCOCO(VisionDataset):
    """
    Dataset class for the MS COCO 2017 dataset.

    Description:
        This class handles the MS COCO 2017 dataset, including downloading, extracting, and organizing the dataset.
        It provides access to the images. For color transfer tasks, annotations are not loaded by default.

    Instructions (Unix System):
        Running the data loader with `download=True` will automatically download the dataset if it is not found in the root directory.
        The dataset is large, so this will take a significant amount of time and disk space.
        - Train images: ~18GB
        - Validation images: ~1GB
        - Annotations: ~241MB
    """

    urls = {
        'train2017': 'http://images.cocodataset.org/zips/train2017.zip',
        'val2017': 'http://images.cocodataset.org/zips/val2017.zip',
        'annotations': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
    }
    
    image_dirs = {
        'train': 'train2017',
        'val': 'val2017'
    }

    def __init__(self, root: str, split: str = 'train', transform: Optional[Callable] = None, target_transform: Optional[Callable] = None, download: bool = True, use_subset: bool = False, subset_size: Optional[int] = None, subset_seed: Optional[int] = None) -> None:
        """
        Initialize the MSCOCO dataset.

        Args:
            root (str): Root directory of the dataset.
            split (str): Split of the dataset ('train' or 'val').
            transform (torchvision.transforms, optional): Transformations to apply to the images. Defaults to None.
            target_transform (torchvision.transforms, optional): Transformations to apply to the target. Defaults to None.
            download (bool): If True, downloads the dataset from the internet if it is not available at root.
            use_subset (bool): Whether to use only a subset of the dataset. Defaults to False.
            subset_size (int, optional): Number of samples to use if use_subset is True. Defaults to None.
            subset_seed (int, optional): Random seed for subset selection. Defaults to None.
        """
        super(MSCOCO, self).__init__(root, transform=transform, target_transform=target_transform)
        
        if split not in ['train', 'val']:
            raise ValueError("split must be one of 'train' or 'val'")
            
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        
        self.image_dir = os.path.join(self.root, self.image_dirs[self.split])
        self.annotations_dir = os.path.join(self.root, 'annotations')

        if download:
            self.download()

        if not self._check_integrity():
            raise RuntimeError('Dataset not found or corrupted. You can use download=True to download it')

        self.image_files = sorted([os.path.join(self.image_dir, f) for f in os.listdir(self.image_dir) if f.lower().endswith('.jpg')])
        
        # Apply subsetting if requested
        if use_subset and subset_size is not None:
            self._apply_subset(subset_size, subset_seed)

    def _check_integrity(self) -> bool:
        return os.path.exists(self.image_dir) and os.path.exists(self.annotations_dir)

    def download(self):
        if self._check_integrity():
            print('Files already downloaded and verified.')
            return

        os.makedirs(self.root, exist_ok=True)

        # Download and extract images for the split
        split_key = f"{self.split}2017"
        img_url = self.urls[split_key]
        zip_path = os.path.join(self.root, f"{split_key}.zip")
        self._download_file(img_url, zip_path)
        self._unzip_file(zip_path, self.root)
        os.remove(zip_path)

        # Download and extract annotations
        if not os.path.exists(self.annotations_dir):
            annot_url = self.urls['annotations']
            zip_path = os.path.join(self.root, "annotations_trainval2017.zip")
            self._download_file(annot_url, zip_path)
            self._unzip_file(zip_path, self.root)
            os.remove(zip_path)

    def _download_file(self, url, path):
        if os.path.exists(path):
            print(f"File already exists: {path}")
            return
        
        print(f"Downloading {url} to {path}")
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024
        
        with open(path, 'wb') as f, tqdm(
            total=total_size, unit='iB', unit_scale=True
        ) as pbar:
            for data in response.iter_content(block_size):
                pbar.update(len(data))
                f.write(data)

    def _unzip_file(self, zip_path, extract_to):
        print(f"Unzipping {zip_path} to {extract_to}")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    
    def _apply_subset(self, subset_size: int, subset_seed: Optional[int] = None) -> None:
        """
        Apply subsetting to the dataset.
        
        Args:
            subset_size (int): Number of samples to use for the subset.
            subset_seed (int, optional): Random seed for subset selection. If None, uses 42 for reproducibility.
        """
        dataset_size = len(self.image_files)
        seed = subset_seed if subset_seed is not None else 42
        random.seed(seed)
        
        if subset_size >= dataset_size:
            # Calculate how many times to repeat the dataset
            repeats = (subset_size + dataset_size - 1) // dataset_size
            print(f"Warning: Requested subset size ({subset_size}) is >= dataset size ({dataset_size}). Repeating dataset {repeats}x to fulfill requirements.")
            
            # Create repeated list with shuffling between repeats
            all_files = []
            for _ in range(repeats):
                files = self.image_files.copy()
                random.shuffle(files)
                all_files.extend(files)
            
            # Trim to exact subset size
            self.image_files = all_files[:subset_size]
            print(f"Using subset of {subset_size} samples (repeated from {dataset_size} originals, seed={seed}).")
            return
        
        # Randomly sample subset_size images
        self.image_files = random.sample(self.image_files, subset_size)
        print(f"Using subset of {subset_size} samples from {dataset_size} total samples (seed={seed}).")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[Any, Any]:
        img_path = self.image_files[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except (IOError, OSError):
            print(f"Warning: Could not load image {img_path}. Skipping.")
            # Return a placeholder or the next valid image
            return self.__getitem__((idx + 1) % len(self))

        # For color transfer, the target is not needed, so we return a dummy target
        target = 0

        if self.transform is not None:
            img = self.transform(img)
        
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target
