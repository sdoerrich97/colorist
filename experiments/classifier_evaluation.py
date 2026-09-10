"""
xAILab Bamberg
University of Bamberg

@description:
Classifier evaluation script for trained models using various augmentation/DG methods.

Evaluates trained classifiers and reports:
- Accuracy
- Balanced Accuracy
- AUC-ROC
- Expected Calibration Error (ECE)

Supports evaluation on train, val, and test splits.
"""

import argparse
import json
from pathlib import Path

import timm
import torch
import torch.nn as nn
from accelerate import Accelerator
from torch import Generator
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from tqdm import tqdm

# Import project modules
from experiments.data import (
    DATASET_SPLITS,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    NUM_CLASSES,
    TASK_TYPE,
    create_dataset,
)
from experiments.utils.preprocessing import ResizeWhileRetainAspectRatio
from experiments.utils.reproducibility import random_seed, worker_seed

# =============================================================================
# Constants
# =============================================================================
DEFAULT_SEED = 265017005

# NOTE: the method lists and the Colorist sweep configuration used to be
# duplicated here as "for reference" constants. They were never read by any
# code path and had drifted out of sync with the real configuration (they
# listed thirteen color spaces and both the direct and regional strategies,
# whereas the method reported in the paper is rgb / direct / mean_std only).
# The single source of truth is scripts/evaluation/classifier_evaluation.sh,
# which builds the weights paths and the metrics.json keys. Do not reintroduce
# a second copy here.


# =============================================================================
# Calibration and Classification Metrics
# =============================================================================
# Implemented in experiments/metrics/classification_metrics.py so they can be
# unit-tested without torch, accelerate or the dataset layer. Re-exported here
# because the CLI and the generated job scripts import them from this module.
from experiments.metrics.classification_metrics import (  # noqa: E402
    compute_ece,
    compute_metrics,
)

__all__ = ["compute_ece", "compute_metrics"]


# =============================================================================
# Data Loading
# =============================================================================
def prepare_dataloader(
    dataset: str,
    data_path: str,
    split: str,
    input_size: int,
    batch_size: int,
    num_workers: int,
    g: Generator,
) -> DataLoader:
    """
    Prepare a dataloader for evaluation.

    Args:
        dataset: Dataset name
        data_path: Path to dataset
        split: Data split ('train', 'val', 'test')
        input_size: Input size for model
        batch_size: Batch size
        num_workers: Number of dataloader workers
        g: Random generator for reproducibility

    Returns:
        DataLoader for the specified split
    """
    # Standard evaluation transform
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            ResizeWhileRetainAspectRatio(size=input_size),
            v2.Normalize(mean=NORMALIZATION_MEAN[dataset], std=NORMALIZATION_STD[dataset]),
        ]
    )

    # Load dataset
    eval_set = create_dataset(
        dataset_name=dataset,
        data_path=data_path,
        split=split,
        transform=transform,
    )

    # Create dataloader
    eval_loader = DataLoader(
        dataset=eval_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=worker_seed,
        generator=g,
    )

    return eval_loader


# =============================================================================
# Model Loading
# =============================================================================
def load_classifier(
    weights_path: str,
    classifier: str,
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    """
    Load a trained classifier model.

    Args:
        weights_path: Path to model weights
        classifier: Classifier architecture name (from timm)
        num_classes: Number of output classes
        device: Device to load model on

    Returns:
        Loaded model in evaluation mode
    """
    # Create model architecture
    model = timm.create_model(classifier, pretrained=False, num_classes=num_classes)

    # Load weights
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)

    # Handle different state dict formats
    if isinstance(state_dict, dict):
        if "model" in state_dict and isinstance(state_dict.get("model"), dict):
            state_dict = state_dict["model"]
        elif "state_dict" in state_dict and isinstance(state_dict.get("state_dict"), dict):
            state_dict = state_dict["state_dict"]

    # Remove 'module.' prefix if present (from DataParallel/DDP)
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace("module.", "")
        new_state_dict[new_key] = value

    # Compare loaded keys against model keys to detect prefix issues
    model_keys = set(model.state_dict().keys())
    loaded_keys = set(new_state_dict.keys())
    overlap = model_keys & loaded_keys

    if len(overlap) < len(model_keys) * 0.5 and loaded_keys:
        # Keys don't match — try auto-remapping common DomainBed prefixes
        print(f"\n  Key mismatch: {len(overlap)}/{len(model_keys)} overlap.")
        print(f"  Loaded sample: {sorted(loaded_keys)[:3]}")
        print(f"  Model sample:  {sorted(model_keys)[:3]}")
        remapped = _try_remap_state_dict(new_state_dict, model.state_dict())
        if remapped is not None:
            new_state_dict = remapped
            print(f"  Auto-remapped to {len(new_state_dict)} keys.")

    # Fail fast on empty state dicts instead of silently using random weights
    if not new_state_dict:
        raise RuntimeError(
            f"Loaded state dict from {weights_path} is empty. "
            f"The model weights file may be corrupt or was saved incorrectly."
        )

    # Load state dict
    try:
        model.load_state_dict(new_state_dict, strict=True)
    except RuntimeError:
        result = model.load_state_dict(new_state_dict, strict=False)
        n_loaded = len(model_keys) - len(result.missing_keys)
        if n_loaded == 0:
            raise RuntimeError(
                f"No weights could be loaded from {weights_path}. "
                f"Loaded keys: {sorted(new_state_dict.keys())[:5]}, "
                f"Expected keys: {sorted(model_keys)[:5]}"
            )
        print(f"\n  \u26a0 Non-strict load: {n_loaded}/{len(model_keys)} params")
        if result.missing_keys:
            print(f"  Missing: {len(result.missing_keys)} keys")
        if result.unexpected_keys:
            print(f"  Unexpected: {len(result.unexpected_keys)} keys")

    model.to(device)
    model.eval()

    return model


def _try_remap_state_dict(loaded: dict, model_state: dict) -> dict | None:
    """
    Attempt to remap loaded state dict keys to match the model.

    Handles DomainBed nn.Sequential prefixes (0.model.*, 1.fc.*)
    and FeaturizerClassifierNetwork prefixes (featurizer.model.*, classifier.fc.*).
    """
    model_keys = set(model_state.keys())

    # Try known prefix patterns
    prefix_patterns = [
        # nn.Sequential format from DomainBed algorithms
        ("0.model.", "1.fc."),
        # FeaturizerClassifierNetwork format
        ("featurizer.model.", "classifier.fc."),
    ]

    # Detect classifier head key names in the model
    head_weight_key = None
    head_bias_key = None
    for k in model_keys:
        if any(s in k for s in ["classifier", "head", "fc"]):
            if "weight" in k:
                head_weight_key = k
            elif "bias" in k:
                head_bias_key = k

    for feat_prefix, cls_prefix in prefix_patterns:
        # Check if loaded keys match this pattern
        has_pattern = any(k.startswith(feat_prefix) for k in loaded)
        if not has_pattern:
            continue

        remapped = {}
        for key, value in loaded.items():
            if key.startswith(feat_prefix):
                new_key = key[len(feat_prefix) :]
                remapped[new_key] = value
            elif key == f"{cls_prefix}weight" and head_weight_key:
                remapped[head_weight_key] = value
            elif key == f"{cls_prefix}bias" and head_bias_key:
                remapped[head_bias_key] = value

        new_overlap = model_keys & set(remapped.keys())
        if len(new_overlap) > len(model_keys) * 0.5:
            return remapped

    return None


# =============================================================================
# Evaluation
# =============================================================================
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    accelerator: Accelerator,
    num_classes: int,
    task_type: str,
    split: str,
) -> dict[str, float]:
    """
    Evaluate a model on a dataset split.

    Args:
        model: Model to evaluate
        dataloader: DataLoader for the split
        accelerator: Accelerator for distributed inference
        num_classes: Number of classes
        task_type: Task type
        split: Split name (for progress bar)

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()

    # Progress bar
    pbar = tqdm(
        total=len(dataloader),
        desc=f"Evaluating {split}",
        ncols=80,
        disable=not accelerator.is_local_main_process,
    )

    # Metrics tracking
    y_true_list = []
    y_pred_list = []
    prediction_fn = nn.Sigmoid() if task_type == "multi-label" else nn.Softmax(dim=1)

    with torch.no_grad():
        for x, y in dataloader:
            # Forward pass
            outputs = model(x)

            # Gather predictions across processes
            gathered_outputs = accelerator.gather_for_metrics(outputs)
            gathered_y = accelerator.gather_for_metrics(y)

            # Store predictions
            y_true_list.append(gathered_y.cpu())
            preds = prediction_fn(gathered_outputs).cpu()

            # Handle potential NaNs
            if torch.isnan(preds).any():
                preds = torch.nan_to_num(preds, nan=1.0 / num_classes)
            y_pred_list.append(preds)

            pbar.update(1)

    pbar.close()

    # Compute metrics
    y_true = torch.cat(y_true_list).numpy()
    y_pred = torch.cat(y_pred_list).numpy()
    metrics = compute_metrics(y_true, y_pred, num_classes, task_type)

    return metrics


# =============================================================================
# JSON Handling
# =============================================================================
def load_or_create_metrics_json(metrics_file: Path) -> dict:
    """Load existing metrics JSON or create new structure."""
    if metrics_file.exists():
        with open(metrics_file) as f:
            return json.load(f)
    return {"metrics": {}}


def update_metrics(
    metrics_data: dict,
    dataset: str,
    classifier: str,
    method: str,
    seed: int,
    split_metrics: dict[str, dict[str, float]],
) -> dict:
    """
    Update metrics data with evaluation results.

    Args:
        metrics_data: Existing metrics dictionary
        dataset: Dataset name
        classifier: Classifier name
        method: Method/augmentation used
        seed: Training seed
        split_metrics: Dictionary of split -> metrics

    Returns:
        Updated metrics dictionary
    """
    if "metrics" not in metrics_data:
        metrics_data["metrics"] = {}

    # Create nested structure: dataset -> classifier -> method -> seed -> split
    if dataset not in metrics_data["metrics"]:
        metrics_data["metrics"][dataset] = {}

    if classifier not in metrics_data["metrics"][dataset]:
        metrics_data["metrics"][dataset][classifier] = {}

    if method not in metrics_data["metrics"][dataset][classifier]:
        metrics_data["metrics"][dataset][classifier][method] = {}

    seed_str = str(seed)
    metrics_data["metrics"][dataset][classifier][method][seed_str] = split_metrics

    return metrics_data


# =============================================================================
# Main Evaluation Function
# =============================================================================
def evaluate_classifier(
    dataset: str,
    data_path: str,
    classifier: str,
    method: str,
    seed: int,
    weights_path: str,
    output_path: str,
    input_size: int = 224,
    batch_size: int = 128,
    num_workers: int = 4,
    splits: list[str] | None = None,
) -> None:
    """
    Evaluate a trained classifier on all specified splits.

    Args:
        dataset: Dataset name
        data_path: Path to dataset
        classifier: Classifier architecture name
        method: Training method/augmentation
        seed: Training seed
        weights_path: Path to model weights
        output_path: Path for output metrics JSON
        input_size: Input image size
        batch_size: Evaluation batch size
        num_workers: Number of dataloader workers
        splits: List of splits to evaluate (default: all available)
    """
    # Initialize accelerator
    accelerator = Accelerator()

    accelerator.print(f"\n{'=' * 70}")
    accelerator.print("Classifier Evaluation")
    accelerator.print(f"{'=' * 70}")
    accelerator.print(f"Dataset: {dataset}")
    accelerator.print(f"Classifier: {classifier}")
    accelerator.print(f"Method: {method}")
    accelerator.print(f"Seed: {seed}")
    accelerator.print(f"Weights: {weights_path}")

    # Get dataset info
    num_classes = NUM_CLASSES[dataset]
    task_type = TASK_TYPE[dataset]
    available_splits = DATASET_SPLITS.get(dataset, ["train", "val", "test"])

    # Determine splits to evaluate
    if splits is None:
        splits = available_splits
    else:
        splits = [s for s in splits if s in available_splits]

    accelerator.print(f"Task type: {task_type}")
    accelerator.print(f"Num classes: {num_classes}")
    accelerator.print(f"Splits to evaluate: {splits}")

    # Check if weights exist
    if not Path(weights_path).exists():
        accelerator.print(f"\n✗ Weights not found: {weights_path}")
        return

    # Set random seed
    g = random_seed(seed_value=seed)

    # Load model
    accelerator.print("\nLoading model...")
    model = load_classifier(
        weights_path=weights_path,
        classifier=classifier,
        num_classes=num_classes,
        device=accelerator.device,
    )
    model = accelerator.prepare(model)
    accelerator.print("✓ Model loaded")

    # Evaluate on each split
    split_metrics = {}

    for split in splits:
        accelerator.print(f"\nEvaluating on {split} split...")

        # Prepare dataloader
        dataloader = prepare_dataloader(
            dataset=dataset,
            data_path=data_path,
            split=split,
            input_size=input_size,
            batch_size=batch_size,
            num_workers=num_workers,
            g=g,
        )
        dataloader = accelerator.prepare(dataloader)

        # Evaluate
        metrics = evaluate_model(
            model=model,
            dataloader=dataloader,
            accelerator=accelerator,
            num_classes=num_classes,
            task_type=task_type,
            split=split,
        )

        split_metrics[split] = metrics

        # Print results
        accelerator.print(f"  Accuracy: {metrics['accuracy']:.4f}")
        accelerator.print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        accelerator.print(f"  AUC: {metrics['auc']:.4f}")
        accelerator.print(f"  ECE: {metrics['ece']:.4f}")

    # Save metrics (only on main process)
    if accelerator.is_main_process:
        output_dir = Path(output_path) / "classifier_evaluation"
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = output_dir / "metrics.json"

        metrics_data = load_or_create_metrics_json(metrics_file)
        metrics_data = update_metrics(
            metrics_data=metrics_data,
            dataset=dataset,
            classifier=classifier,
            method=method,
            seed=seed,
            split_metrics=split_metrics,
        )

        with open(metrics_file, "w") as f:
            json.dump(metrics_data, f, indent=2)

        accelerator.print(f"\n✓ Metrics saved to: {metrics_file}")

    accelerator.print(f"\n{'=' * 70}")
    accelerator.print("Evaluation Complete")
    accelerator.print(f"{'=' * 70}")


# =============================================================================
# Main
# =============================================================================
def main():
    """Parse arguments and run evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained classifiers",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument("--data_path", type=str, required=True, help="Path to dataset")
    parser.add_argument(
        "--classifier", type=str, required=True, help="Classifier architecture (from timm)"
    )
    parser.add_argument(
        "--method", type=str, required=True, help="Training method/augmentation used"
    )
    parser.add_argument("--seed", type=int, required=True, help="Training seed")
    parser.add_argument("--weights_path", type=str, required=True, help="Path to model weights")

    # Optional arguments
    parser.add_argument(
        "--output_path", type=str, default="./results", help="Path for output metrics"
    )
    parser.add_argument("--input_size", type=int, default=224, help="Input image size")
    parser.add_argument("--batch_size", type=int, default=128, help="Evaluation batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=None,
        help="Splits to evaluate (default: all available)",
    )

    args = parser.parse_args()

    evaluate_classifier(
        dataset=args.dataset,
        data_path=args.data_path,
        classifier=args.classifier,
        method=args.method,
        seed=args.seed,
        weights_path=args.weights_path,
        output_path=args.output_path,
        input_size=args.input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        splits=args.splits,
    )


if __name__ == "__main__":
    main()
