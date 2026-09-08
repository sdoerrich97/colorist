#!/usr/bin/env python3
"""
MedMNIST Dataset Statistics

This script computes the dataset statistics (mean and standard deviation) for all 12 MedMNIST 2D datasets 
and displays their number of classes.

These statistics are computed from the training set and can be used for proper normalization during 
model training and evaluation.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import medmnist
from medmnist import INFO
from tqdm import tqdm
from torchvision.transforms import v2

print(f"MedMNIST version: {medmnist.__version__}")

# ==============================================================================
# 2. List Available 2D MedMNIST Datasets
# ==============================================================================

# Filter for 2D datasets only (exclude 3D datasets)
dataset_2d_names = [name for name in INFO.keys() if '3d' not in name.lower()]

print(f"\nFound {len(dataset_2d_names)} 2D datasets:")
for i, name in enumerate(dataset_2d_names, 1):
    info = INFO[name]
    print(f"{i:2d}. {name:15s} - {info['task']:15s} - {len(info['label'])} classes")

# ==============================================================================
# 3. Define Function to Compute Dataset Statistics
# ==============================================================================
def compute_dataset_statistics(dataset_name, size=224, root='/data/local/colorist/data/medmnist', batch_size=256):
    """
    Compute mean and std for a MedMNIST dataset by loading all images into a single tensor.
    
    For grayscale datasets, as_rgb=True will replicate the single channel to 3 channels,
    resulting in identical statistics across all channels. This is expected and correct
    for use with the colorist framework which expects RGB inputs.
    
    Args:
        dataset_name: Name of the MedMNIST dataset
        size: Image size (28, 64, 128, or 224)
        root: Root directory for downloading/caching datasets
        batch_size: Batch size for DataLoader (used for loading)
        
    Returns:
        dict: Dictionary containing statistics and metadata
    """
    import os
    import urllib.request
    
    # Create root directory if it doesn't exist
    os.makedirs(root, exist_ok=True)
    
    # Get dataset info
    info = INFO[dataset_name]  
    
    # Dynamically load the dataset class
    DataClass = getattr(medmnist, info['python_class'])
    
    # Define transform: ToTensor converts PIL to tensor and normalizes to [0, 1]
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),  # Converts PIL Image to tensor and scales to [0, 1]
    ])
    
    # Load training data with as_rgb=True to ensure all datasets are in RGB format
    train_dataset = DataClass(split='train', as_rgb=True, root=root, size=size, transform=transform, download=True)
    
    # Create DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"Loading {len(train_dataset)} images into tensor...")
    
    # Load all images into a single tensor
    all_images = []
    for images, _ in tqdm(train_loader, desc=f"Loading {dataset_name}", leave=False):
        all_images.append(images)
    
    # Concatenate all batches into a single tensor
    # Shape: (N, 3, H, W) where N is number of samples
    all_images = torch.cat(all_images, dim=0)
    
    print(f"Loaded tensor shape: {all_images.shape}")
    print(f"Tensor dtype: {all_images.dtype}")
    print(f"Value range: [{all_images.min().item():.4f}, {all_images.max().item():.4f}]")
    
    # Compute mean and std per channel
    # Mean: compute over dimensions (batch, height, width), keep channel dimension
    mean = all_images.mean(dim=[0, 2, 3])  # Shape: (3,)
    
    # Std: compute over dimensions (batch, height, width), keep channel dimension
    std = all_images.std(dim=[0, 2, 3])  # Shape: (3,)
    
    # Convert to numpy for easier handling
    mean_np = mean.numpy()
    std_np = std.numpy()
    
    # Check if dataset is originally grayscale (all channels have same values)
    is_grayscale = np.allclose(mean_np[0], mean_np[1]) and np.allclose(mean_np[1], mean_np[2])
    
    return {
        'dataset_name': dataset_name,
        'n_samples_train': len(train_dataset),
        'n_channels': 3,  # Always 3 due to as_rgb=True
        'n_classes': len(info['label']),
        'task': info['task'],
        'is_originally_grayscale': is_grayscale,
        'original_n_channels': info['n_channels'],
        'mean': tuple(mean_np),
        'std': tuple(std_np)
    }

# ==============================================================================
# 4. Compute Statistics for All 2D MedMNIST Datasets
# ==============================================================================

# Compute statistics for all 2D datasets
results = []

print("\nComputing statistics for all 2D MedMNIST datasets at 224x224 resolution...")
print("=" * 80)

for dataset_name in tqdm(dataset_2d_names, desc="Processing datasets"):
    try:
        stats = compute_dataset_statistics(dataset_name, size=224)
        results.append(stats)
        grayscale_marker = " [Originally Grayscale]" if stats['is_originally_grayscale'] else ""
        print(f"\n✓ {dataset_name:15s} - {stats['n_samples_train']:5d} samples, {stats['n_classes']:2d} classes{grayscale_marker}")
        print(f"  Mean: {stats['mean']}")
        print(f"  Std:  {stats['std']}")
    except Exception as e:
        print(f"\n✗ {dataset_name:15s} - Failed: {e}")

print("\n" + "=" * 80)
print(f"Successfully processed {len(results)}/{len(dataset_2d_names)} datasets")

# ==============================================================================
# 5. Display Results in a Formatted Table
# ==============================================================================

# Create DataFrame for easy viewing
df = pd.DataFrame(results)

# Format mean and std as strings for better display (always 3 channels due to as_rgb=True)
df['mean_formatted'] = df['mean'].apply(lambda x: f"({x[0]:.4f}, {x[1]:.4f}, {x[2]:.4f})")
df['std_formatted'] = df['std'].apply(lambda x: f"({x[0]:.4f}, {x[1]:.4f}, {x[2]:.4f})")

# Mark originally grayscale datasets
df['type'] = df['is_originally_grayscale'].apply(lambda x: 'Gray→RGB' if x else 'RGB')

# Select columns for display
display_df = df[['dataset_name', 'type', 'task', 'n_samples_train', 'n_classes', 'mean_formatted', 'std_formatted']]
display_df.columns = ['Dataset', 'Type', 'Task', 'Train Samples', 'Classes', 'Mean (R,G,B)', 'Std (R,G,B)']

print("\n" + "=" * 120)
print("MedMNIST 2D Datasets Statistics (224x224 resolution)")
print("=" * 120)
print(display_df.to_string(index=False))

# ==============================================================================
# 6. Generate Python Code for Constants File
# ==============================================================================

print("\n" + "=" * 80)
print("Python code for NORMALIZATION_MEAN in _constants.py:")
print("=" * 80)
print("\n# MedMNIST 2D datasets (computed from training set at 224x224)")
for result in results:
    mean_str = f"({result['mean'][0]:.4f}, {result['mean'][1]:.4f}, {result['mean'][2]:.4f})" if result['n_channels'] == 3 else f"({result['mean'][0]:.4f},)"
    print(f'"{result["dataset_name"]}": {mean_str},')

print("\n" + "=" * 80)
print("Python code for NORMALIZATION_STD in _constants.py:")
print("=" * 80)
print("\n# MedMNIST 2D datasets (computed from training set at 224x224)")
for result in results:
    std_str = f"({result['std'][0]:.4f}, {result['std'][1]:.4f}, {result['std'][2]:.4f})" if result['n_channels'] == 3 else f"({result['std'][0]:.4f},)"
    print(f'"{result["dataset_name"]}": {std_str},')

print("\n" + "=" * 80)
print("Python code for NUM_CLASSES in _constants.py:")
print("=" * 80)
print("\n# MedMNIST 2D datasets")
for result in results:
    task_info = INFO[result['dataset_name']]
    description = f"{task_info.get('title', 'Unknown')}"
    print(f'"{result["dataset_name"]}": {result["n_classes"]},  # {description}')

# ==============================================================================
# 7. Summary Statistics
# ==============================================================================

print("\n" + "=" * 80)
print("Summary Statistics:")
print("=" * 80)
print(f"\nTotal 2D datasets processed: {len(results)}")
print(f"Total training samples: {sum(r['n_samples_train'] for r in results):,}")
print(f"\nDatasets by number of classes:")
class_counts = df.groupby('n_classes').size().sort_index()
for n_classes, count in class_counts.items():
    print(f"  {n_classes:2d} classes: {count} dataset(s)")

print(f"\nDatasets by task type:")
task_counts = df.groupby('task').size()
for task, count in task_counts.items():
    print(f"  {task:20s}: {count} dataset(s)")

print(f"\nDatasets by number of channels:")
channel_counts = df.groupby('n_channels').size()
for n_channels, count in channel_counts.items():
    channel_type = "Grayscale" if n_channels == 1 else "RGB"
    print(f"  {n_channels} channel ({channel_type}): {count} dataset(s)")

print("\n" + "=" * 80)
print("Script completed successfully!")
print("=" * 80)
