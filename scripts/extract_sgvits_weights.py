#!/usr/bin/env python3
"""
Extract SGVITS model weights from an Accelerate checkpoint directory.

This script loads the model weights from a latest (or any) Accelerate checkpoint
without modifying or renaming the checkpoint, and saves them as a standalone .pth
file that can be used directly for inference.

Usage:
    python scripts/extract_sgvits_weights.py \
        --checkpoint_path /path/to/checkpoints/sgvits/dataset-dataset_latest \
        --output_path /path/to/output/model_weights.pth

    # Or use short flags:
    python scripts/extract_sgvits_weights.py \
        -c /path/to/checkpoints/sgvits/dataset-dataset_latest \
        -o /path/to/output/model_weights.pth

The checkpoint directory is expected to be an Accelerate save_state() directory
containing model weights (model.safetensors or pytorch_model.bin).
"""

import argparse
import pickle
import sys
from pathlib import Path

import torch


def find_model_weights(checkpoint_dir: Path) -> Path:
    """
    Locate the model weights file within an Accelerate checkpoint directory.

    Accelerate may save weights in different formats depending on the version
    and configuration. This searches for them in priority order.
    """
    # Accelerate typically nests model weights in a subdirectory
    candidates = [
        # safetensors format (newer accelerate versions)
        list(checkpoint_dir.glob("**/model.safetensors")),
        # PyTorch bin format
        list(checkpoint_dir.glob("**/pytorch_model.bin")),
        # Older accelerate format
        list(checkpoint_dir.glob("**/model.pt")),
    ]

    for matches in candidates:
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"No model weights found in {checkpoint_dir}. "
        f"Expected model.safetensors, pytorch_model.bin, or model.pt "
        f"within the checkpoint directory.\n"
        f"Contents: {list(checkpoint_dir.rglob('*'))}"
    )


def load_accelerate_model_weights(weights_path: Path) -> dict:
    """Load model state dict from an Accelerate-saved weights file."""
    if weights_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file

            return load_file(str(weights_path))
        except ImportError as exc:
            raise ImportError(
                "safetensors package required to load .safetensors files. "
                "Install with: pip install safetensors"
            ) from exc
    else:
        return torch.load(str(weights_path), map_location="cpu")


def get_checkpoint_metadata(checkpoint_dir: Path) -> dict:
    """Read training metadata from checkpoint if available."""
    metadata_path = checkpoint_dir / "training_metadata.pkl"
    if metadata_path.exists():
        with open(metadata_path, "rb") as f:
            try:
                return pickle.load(f)
            except Exception:
                return {}
    return {}


def validate_weights(state_dict: dict) -> dict:
    """
    Validate and clean up the state dict.

    Accelerate may wrap model keys with prefixes like 'module.' (DDP) or
    '_orig_mod.' (torch.compile). Strip these for a clean portable state dict.
    """
    cleaned = {}
    prefixes_to_strip = ["module.", "_orig_mod."]

    for key, value in state_dict.items():
        clean_key = key
        for prefix in prefixes_to_strip:
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix) :]
        cleaned[clean_key] = value

    return cleaned


def main():
    parser = argparse.ArgumentParser(
        description="Extract SGVITS model weights from an Accelerate checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-c",
        "--checkpoint_path",
        type=str,
        required=True,
        help=(
            "Path to the Accelerate checkpoint directory "
            "(e.g., checkpoints/sgvits/dataset-dataset_latest)"
        ),
    )
    parser.add_argument(
        "-o",
        "--output_path",
        type=str,
        required=True,
        help="Path to save the extracted model weights (.pth file)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=False,
        help="Validate by instantiating the SGVITSNet and loading the weights",
    )
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_path)
    output_path = Path(args.output_path)

    # Validate input
    if not checkpoint_dir.exists():
        print(f"Error: Checkpoint directory does not exist: {checkpoint_dir}")
        sys.exit(1)

    if not checkpoint_dir.is_dir():
        print(f"Error: {checkpoint_dir} is not a directory")
        sys.exit(1)

    # Print checkpoint metadata if available
    metadata = get_checkpoint_metadata(checkpoint_dir)
    if metadata:
        print("Checkpoint metadata:")
        for k, v in metadata.items():
            print(f"  {k}: {v}")
    else:
        print("No training metadata found in checkpoint.")

    # Find and load model weights
    print(f"\nSearching for model weights in: {checkpoint_dir}")
    weights_path = find_model_weights(checkpoint_dir)
    print(f"Found weights: {weights_path}")

    state_dict = load_accelerate_model_weights(weights_path)
    print(f"Loaded state dict with {len(state_dict)} parameters")

    # Clean up state dict (strip DDP/compile prefixes)
    state_dict = validate_weights(state_dict)

    # Optionally validate by loading into the actual model
    if args.validate:
        print("\nValidating weights against SGVITSNet architecture...")
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from experiments.reference_methods.medical_color_transfer.sgvits.net import SGVITSNet

            model = SGVITSNet(
                img_size=224,
                in_channel=3,
                num_mixes=4,
                patch_size=16,
                embedding_dim=768,
                depth=12,
                num_heads=16,
                mlp_ratio=4.0,
                norm_layer="nn.LayerNorm",
            )
            model.load_state_dict(state_dict, strict=True)
            print("Validation successful: all weights loaded correctly.")
        except Exception as e:
            print(f"Warning: Validation failed: {e}")
            print("Saving weights anyway — they may still be usable.")

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, str(output_path))
    print(f"\nSaved model weights to: {output_path}")
    print(f"File size: {output_path.stat().st_size / (1024 * 1024):.1f} MB")


if __name__ == "__main__":
    main()
