"""
Script to extract dataset statistics and update _constants.py.

Statistics computed per dataset / split:
    - Class labels (int -> name mapping)
    - Samples per split (N)
    - Class incidence rates  P_c = n_c / N
    - Imbalance Ratio        IR  = max(n_c) / min(n_c)
    - Normalized Shannon Entropy
                             H   = -(1/ln k) * sum_c P_c * ln(P_c)  in [0, 1]
    - Per-channel mean and std (computed from raw pixel values)
    - Image dimension statistics (min / max / avg height and width)

Static metadata (modality, color space, bit depth) is hardcoded in
DATASET_METADATA below and written into the auto-generated section of
_constants.py together with all computed statistics.

Additionally a LaTeX dataset-summary table is written to --output_tex.
"""

import os
import sys

# Add project root to sys.path so "experiments" is importable
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import json
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from collections import defaultdict
import torchvision.transforms as transforms

try:
    from experiments.data._factory import CustomDataset
    from experiments.data import _constants
except ImportError as e:
    print(f"Error importing modules: {e}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Static metadata  (modality, color space, bit depth — cannot be computed)
# ---------------------------------------------------------------------------
DATASET_METADATA = {
    "camelyon17wilds": {
        "display_name": "Camelyon17-WILDS",
        "modality": "H\\&E Histopathology",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "epistr": {
        "display_name": "EpiStr",
        "modality": "H\\&E Histopathology",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "peripheral_blood": {
        "display_name": "Peripheral Blood",
        "modality": "Blood Cell Microscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "bone_marrow_smears_and_peripheral_blood": {
        "display_name": "Bone Marrow",
        "modality": "Bone Marrow Cytology",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "fitzpatrick17k": {
        "display_name": "Fitzpatrick17k",
        "modality": "Dermatoscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "ddi": {
        "display_name": "DDI",
        "modality": "Dermatoscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "retina": {
        "display_name": "Retina",
        "modality": "Fundus Photography",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "pathmnist": {
        "display_name": "PathMNIST",
        "modality": "Colon Pathology",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "chestmnist": {
        "display_name": "ChestMNIST",
        "modality": "Chest X-Ray",
        "color_space": "Grayscale",
        "bit_depth": "8-bit",
    },
    "dermamnist": {
        "display_name": "DermaMNIST",
        "modality": "Dermatoscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "octmnist": {
        "display_name": "OCTMNIST",
        "modality": "Retinal OCT",
        "color_space": "Grayscale",
        "bit_depth": "8-bit",
    },
    "pneumoniamnist": {
        "display_name": "PneumoniaMNIST",
        "modality": "Chest X-Ray",
        "color_space": "Grayscale",
        "bit_depth": "8-bit",
    },
    "retinamnist": {
        "display_name": "RetinaMNIST",
        "modality": "Fundus Photography",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "breastmnist": {
        "display_name": "BreastMNIST",
        "modality": "Breast Ultrasound",
        "color_space": "Grayscale",
        "bit_depth": "8-bit",
    },
    "bloodmnist": {
        "display_name": "BloodMNIST",
        "modality": "Blood Cell Microscopy",
        "color_space": "RGB",
        "bit_depth": "8-bit",
    },
    "tissuemnist": {
        "display_name": "TissueMNIST",
        "modality": "Kidney Cortex Microscopy",
        "color_space": "Grayscale",
        "bit_depth": "8-bit",
    },
    "organamnist": {
        "display_name": "OrganAMNIST",
        "modality": "Abdominal CT",
        "color_space": "Grayscale",
        "bit_depth": "8-bit",
    },
    "organcmnist": {
        "display_name": "OrganCMNIST",
        "modality": "Abdominal CT",
        "color_space": "Grayscale",
        "bit_depth": "8-bit",
    },
    "organsmnist": {
        "display_name": "OrganSMNIST",
        "modality": "Abdominal CT",
        "color_space": "Grayscale",
        "bit_depth": "8-bit",
    },
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(
        description="Extract dataset statistics and update _constants.py"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/data/local/colorist/data",
        help="Path to data directory",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=os.path.join(current_dir, "_constants.py"),
        help="Path to _constants.py to update",
    )
    parser.add_argument(
        "--output_tex",
        type=str,
        default=os.path.join(current_dir, "dataset_table.tex"),
        help="Path for the generated LaTeX dataset table",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Label extraction
# ---------------------------------------------------------------------------
def get_dataset_labels(dataset, dataset_name):
    """
    Attempt to retrieve class label mappings (int -> class_name) from the dataset.
    Tries multiple introspection strategies before falling back to hardcoded values.
    """
    # 1. MedMNIST top-level info dict
    if hasattr(dataset, 'info') and 'label' in dataset.info:
        labels = dataset.info['label']
        if isinstance(labels, dict):
            return {int(k): v for k, v in labels.items()}

    # Unwrap CustomDataset wrapper
    inner_ds = dataset
    if hasattr(dataset, 'dataset'):
        inner_ds = dataset.dataset

    # 1b. MedMNIST inner dataset info dict
    if hasattr(inner_ds, 'info') and 'label' in inner_ds.info:
        labels = inner_ds.info['label']
        if isinstance(labels, dict):
            return {int(k): v for k, v in labels.items()}

    # 2. Peripheral Blood / Bone Marrow (COMMON_CLASSES list)
    if hasattr(inner_ds, 'COMMON_CLASSES') and isinstance(inner_ds.COMMON_CLASSES, list):
        return {i: c for i, c in enumerate(inner_ds.COMMON_CLASSES)}

    # 3. Fitzpatrick17k (label_to_int dict)
    if hasattr(inner_ds, 'label_to_int') and isinstance(inner_ds.label_to_int, dict):
        return {v: k for k, v in inner_ds.label_to_int.items()}

    # 4. torchvision ImageFolder (.classes list)
    if hasattr(inner_ds, 'classes') and isinstance(inner_ds.classes, list):
        return {i: c for i, c in enumerate(inner_ds.classes)}

    # 4b. ImageFolder (.class_to_idx dict)
    if hasattr(inner_ds, 'class_to_idx') and isinstance(inner_ds.class_to_idx, dict):
        return {v: k for k, v in inner_ds.class_to_idx.items()}

    # 5. Hardcoded fallbacks
    _fallbacks = {
        'camelyon17wilds': {0: 'normal', 1: 'tumor'},
        'epistr':          {0: 'epithelium', 1: 'stroma'},
        'ddi':             {0: 'benign', 1: 'malignant'},
        'retina': {
            0: 'no_DR', 1: 'mild', 2: 'moderate',
            3: 'severe', 4: 'proliferative_DR',
        },
        'pneumoniamnist':  {0: 'normal', 1: 'pneumonia'},
        'breastmnist':     {0: 'malignant', 1: 'normal_benign'},
    }
    return _fallbacks.get(dataset_name, {})


# ---------------------------------------------------------------------------
# Statistics computation
# ---------------------------------------------------------------------------
def compute_statistics_unbatched(dataset, task_type):
    """
    Iterate over the dataset (batch_size=1) and compute:
      - per-channel mean / std  (Welford-style two-pass via sum / sum-of-squares)
      - image dimension min / max / avg
      - absolute class counts  (int -> int)
      - class incidence rates  P_c = n_c / N  (rounded to 6 dp)

    Returns
    -------
    dict with keys:
        n_samples, mean, std, height, width, incidence, raw_class_counts
    """
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    n_samples = 0
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    pixel_count = 0

    heights = []
    widths = []
    raw_class_counts = defaultdict(int)

    for imgs, targets in tqdm(loader, desc="Computing stats", leave=False):
        imgs = imgs.double()

        batch_size = imgs.shape[0]
        n_samples += batch_size

        h, w = imgs.shape[2], imgs.shape[3]
        heights.append(h)
        widths.append(w)

        # Accumulate channel statistics
        flattened = imgs.view(3, -1)
        channel_sum += flattened.sum(dim=1)
        channel_sq_sum += (flattened ** 2).sum(dim=1)
        pixel_count += h * w * batch_size

        # Class counts
        if task_type in ("multi-class", "binary-class", "ordinal"):
            if targets.numel() == 1:
                raw_class_counts[int(targets.item())] += 1
        elif task_type == "multi-label":
            t = targets[0]
            for cls_idx, val in enumerate(t):
                if val > 0:
                    raw_class_counts[int(cls_idx)] += 1

    # Mean and std  (E[X] / sqrt(E[X^2] - E[X]^2))
    if pixel_count > 0:
        mean_t = channel_sum / pixel_count
        mean_sq_t = channel_sq_sum / pixel_count
        std_t = torch.sqrt(torch.clamp(mean_sq_t - mean_t ** 2, min=0))
        mean = [round(x, 4) for x in mean_t.tolist()]
        std = [round(x, 4) for x in std_t.tolist()]
    else:
        mean = [0.0, 0.0, 0.0]
        std = [0.0, 0.0, 0.0]

    # Image dimension statistics
    h_stats = (
        {"min": int(min(heights)), "max": int(max(heights)),
         "avg": round(sum(heights) / len(heights), 2)}
        if heights else {"min": 0, "max": 0, "avg": 0}
    )
    w_stats = (
        {"min": int(min(widths)), "max": int(max(widths)),
         "avg": round(sum(widths) / len(widths), 2)}
        if widths else {"min": 0, "max": 0, "avg": 0}
    )

    # Incidence rates
    sorted_counts = dict(sorted(raw_class_counts.items()))
    incidence = (
        {k: round(v / n_samples, 6) for k, v in sorted_counts.items()}
        if n_samples > 0 else {}
    )

    return {
        "n_samples": n_samples,
        "mean": mean,
        "std": std,
        "height": h_stats,
        "width": w_stats,
        "incidence": incidence,
        "raw_class_counts": dict(sorted_counts),
    }


def compute_imbalance_ratio(raw_class_counts):
    """
    Imbalance Ratio: IR = max(n_c) / min(n_c) over non-zero classes.

    Returns 1.0 if only one class is present.
    """
    counts = [v for v in raw_class_counts.values() if v > 0]
    if len(counts) <= 1:
        return 1.0
    return round(max(counts) / min(counts), 4)


def compute_normalized_shannon_entropy(raw_class_counts, n_classes):
    """
    Normalized Shannon Entropy (natural log):
        H = -(1 / ln(k)) * sum_c P_c * ln(P_c),   P_c = n_c / N

    Returns a float in [0, 1] (rounded to 4 dp).
    Returns 0.0 when n_classes <= 1 or no counts are available.
    """
    if n_classes <= 1 or not raw_class_counts:
        return 0.0

    total = sum(raw_class_counts.values())
    if total == 0:
        return 0.0

    max_H = np.log(n_classes)
    if max_H == 0:
        return 0.0

    pis = [v / total for v in raw_class_counts.values() if v > 0]
    H = -(1.0 / max_H) * sum(p * np.log(p) for p in pis)
    return round(float(H), 4)


# ---------------------------------------------------------------------------
# _constants.py auto-generated section updater
# ---------------------------------------------------------------------------
def update_constants_file(filepath, new_data):
    """
    Append (or replace) the auto-generated statistics section in _constants.py.
    Each entry in new_data is written as a top-level Python dict literal.
    """
    print(f"\nUpdating {filepath}...")

    lines_to_add = [
        "\n# ============================================",
        "# Detailed Dataset Statistics (Auto-generated)",
        "# ============================================",
    ]

    for name, data in new_data.items():
        lines_to_add.append(f"\n{name} = {{")
        for dataset_key, dataset_val in data.items():
            lines_to_add.append(f"    # {dataset_key}")
            val_str = json.dumps(dataset_val, indent=4).replace("null", "None")
            val_lines = val_str.split("\n")
            indented_val = val_lines[0] + "\n" + "\n".join(
                "    " + line for line in val_lines[1:]
            )
            lines_to_add.append(f'    "{dataset_key}": {indented_val},')
        lines_to_add.append("}")

    try:
        with open(filepath, "r") as f:
            content = f.read()

        separator = "# Detailed Dataset Statistics (Auto-generated)"
        if separator in content:
            content = content.split(separator)[0]
            content = content.rstrip("\n =# ") + "\n"

        with open(filepath, "w") as f:
            f.write(content + "\n".join(lines_to_add) + "\n")

        print("  _constants.py updated.")
    except Exception as e:
        print(f"  Failed to update file: {e}")


# ---------------------------------------------------------------------------
# LaTeX table generator
# ---------------------------------------------------------------------------
def _fmt_n(n):
    """Format sample count as LaTeX: $x,xxx$ or --- if unavailable."""
    return f"${n:,}$" if n is not None else "---"


def generate_tex_table(
    samples_per_split,
    imbalance_ratio_dict,
    normalized_shannon_entropy_dict,
    num_classes,
    output_path,
):
    """
    Write a LaTeX dataset-summary table to output_path.

    Columns: Dataset (cite), Imaging Modality, Color Space, #C,
             Train / Val / Test, IR (train split), H (train split).
    """
    # Canonical display order
    ordered_keys = [
        "camelyon17wilds",
        "epistr",
        "peripheral_blood",
        "bone_marrow_smears_and_peripheral_blood",
        "fitzpatrick17k",
        "ddi",
        "retina",
        "pathmnist",
        "chestmnist",
        "dermamnist",
        "octmnist",
        "pneumoniamnist",
        "retinamnist",
        "breastmnist",
        "bloodmnist",
        "tissuemnist",
        "organamnist",
        "organcmnist",
        "organsmnist",
    ]

    rows = []
    for key in ordered_keys:
        meta = DATASET_METADATA.get(key, {})
        display  = meta.get("display_name", key)
        modality = meta.get("modality", "---")
        cspace   = meta.get("color_space", "---")
        n_cls    = num_classes.get(key, "---")

        splits   = samples_per_split.get(key, {})
        split_str = (
            f"{_fmt_n(splits.get('train'))} / "
            f"{_fmt_n(splits.get('val'))} / "
            f"{_fmt_n(splits.get('test'))}"
        )

        ir = imbalance_ratio_dict.get(key, {}).get("train")
        h  = normalized_shannon_entropy_dict.get(key, {}).get("train")
        ir_str = f"{ir:.2f}" if ir is not None else "---"
        h_str  = f"{h:.4f}" if h  is not None else "---"

        rows.append(
            f"        {display}~\\cite{{TODO}} & {modality} & {cspace}"
            f" & {n_cls} & {split_str} & {ir_str} & {h_str} \\\\"
        )

    table = (
        r"\begin{table}[t]" + "\n"
        r"\caption{Dataset details. "
        r"Imaging modality, color space (Color), number of classes (\# C), "
        r"predefined data splits (Train / Val / Test), "
        r"Imbalance Ratio ($\mathrm{IR} = \max_c(n_c) / \min_c(n_c)$), "
        r"and Normalized Shannon Entropy "
        r"($H = -\frac{1}{\ln k}\sum_{c}P_c\ln P_c \in [0,1]$), "
        r"both computed on the training split.}" + "\n"
        r"\label{tab:dataset_stats}" + "\n"
        r"    \centering" + "\n"
        r"    \setlength{\tabcolsep}{5pt}" + "\n"
        r"    \begin{tabular}{l l c r r r r}" + "\n"
        r"        \toprule" + "\n"
        r"        Dataset & Imaging Modality & Color & \# C"
        r" & Train / Val / Test & IR & $H$ \\" + "\n"
        r"        \midrule" + "\n"
        + "\n".join(rows) + "\n"
        r"        \bottomrule" + "\n"
        r"    \end{tabular}" + "\n"
        r"\end{table}" + "\n"
    )

    try:
        with open(output_path, "w") as f:
            f.write(table)
        print(f"  LaTeX table written to {output_path}")
    except Exception as e:
        print(f"  Failed to write LaTeX table: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = get_args()

    # Accumulators
    samples_per_split             = {}
    incidence_rates               = {}
    normalization_mean_split      = {}
    normalization_std_split       = {}
    image_dim_stats               = {}
    class_labels_dict             = {}
    imbalance_ratio_dict          = {}
    normalized_shannon_entropy_dict = {}

    datasets_to_process = _constants.DATASET_SPLITS
    print(f"Processing {len(datasets_to_process)} datasets...")

    for dataset_name, splits in datasets_to_process.items():
        print(f"\nAnalyzing {dataset_name}...")

        samples_per_split[dataset_name]               = {}
        incidence_rates[dataset_name]                 = {}
        normalization_mean_split[dataset_name]        = {}
        normalization_std_split[dataset_name]         = {}
        image_dim_stats[dataset_name]                 = {}
        imbalance_ratio_dict[dataset_name]            = {}
        normalized_shannon_entropy_dict[dataset_name] = {}

        task_type  = _constants.TASK_TYPE.get(dataset_name, "multi-class")
        n_classes  = _constants.NUM_CLASSES.get(dataset_name, 0)
        labels_found = False

        for split in splits:
            print(f"  Split: {split}")
            try:
                ds = CustomDataset(
                    dataset_name=dataset_name,
                    data_path=args.data_dir,
                    split=split,
                    transform=transforms.ToTensor(),
                    download=True,
                )

                # Retrieve class labels once (from the first successfully loaded split)
                if not labels_found:
                    labels = get_dataset_labels(ds, dataset_name)
                    if labels:
                        class_labels_dict[dataset_name] = labels
                        labels_found = True

                stats      = compute_statistics_unbatched(ds, task_type)
                raw_counts = stats["raw_class_counts"]

                samples_per_split[dataset_name][split]          = stats["n_samples"]
                incidence_rates[dataset_name][split]            = stats["incidence"]
                normalization_mean_split[dataset_name][split]   = stats["mean"]
                normalization_std_split[dataset_name][split]    = stats["std"]
                image_dim_stats[dataset_name][split]            = {
                    "height": stats["height"],
                    "width":  stats["width"],
                }
                imbalance_ratio_dict[dataset_name][split] = (
                    compute_imbalance_ratio(raw_counts)
                )
                normalized_shannon_entropy_dict[dataset_name][split] = (
                    compute_normalized_shannon_entropy(raw_counts, n_classes)
                )

            except Exception as e:
                print(f"  Error processing {dataset_name} {split}: {e}")
                import traceback
                traceback.print_exc()

    # Build metadata dict for _constants.py (exclude display_name)
    metadata_for_constants = {
        k: {
            "modality":    v["modality"],
            "color_space": v["color_space"],
            "bit_depth":   v["bit_depth"],
        }
        for k, v in DATASET_METADATA.items()
    }

    # Write everything into the auto-generated section of _constants.py
    update_constants_file(
        args.output_file,
        {
            "CLASS_LABELS":                  class_labels_dict,
            "SAMPLES_PER_SPLIT":             samples_per_split,
            "INCIDENCE_RATES":               incidence_rates,
            "IMBALANCE_RATIO":               imbalance_ratio_dict,
            "NORMALIZED_SHANNON_ENTROPY":    normalized_shannon_entropy_dict,
            "NORMALIZATION_MEAN_PER_SPLIT":  normalization_mean_split,
            "NORMALIZATION_STD_PER_SPLIT":   normalization_std_split,
            "IMAGE_DIMENSIONS":              image_dim_stats,
            "DATASET_METADATA":              metadata_for_constants,
        },
    )

    # Generate LaTeX table
    generate_tex_table(
        samples_per_split=samples_per_split,
        imbalance_ratio_dict=imbalance_ratio_dict,
        normalized_shannon_entropy_dict=normalized_shannon_entropy_dict,
        num_classes=_constants.NUM_CLASSES,
        output_path=args.output_tex,
    )


if __name__ == "__main__":
    main()
