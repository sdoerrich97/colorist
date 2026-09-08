"""
xAILab Bamberg
University of Bamberg

@description:
Generate LaTeX tables summarizing color transfer evaluation metrics across multiple
datasets and methods.
"""

import json
import numpy as np
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

# Constants
MEDMNIST_DATASETS = [
    "bloodmnist", "breastmnist", "chestmnist", "dermamnist", "octmnist",
    "organamnist", "organcmnist", "organsmnist", "pathmnist",
    "pneumoniamnist", "retinamnist", "tissuemnist"
]

# Colored MedMNIST datasets
MEDMNIST_COLORED = [
    "bloodmnist", "dermamnist", "pathmnist", "retinamnist"
]

# Grayscale MedMNIST datasets
MEDMNIST_GRAYSCALE = [
    "breastmnist", "chestmnist", "octmnist", "organamnist",
    "organcmnist", "organsmnist", "pneumoniamnist", "tissuemnist"
]

# Other (non-MedMNIST) datasets
OTHER_DATASETS = [
    "epistr", "camelyon17wilds", "fitzpatrick17k", "ddi",
    "peripheral_blood",
    "bone_marrow_smears_and_peripheral_blood", "retina"
]

# Curated subset of datasets for dedicated per-dataset tables
CURATED_DATASETS = [
    "bloodmnist", "breastmnist", "pneumoniamnist",
    "camelyon17wilds", "epistr"
]

# Colorist method definitions for loading from color_space / color_space_advanced
# Each entry: (results_subdir, color_space, strategy_key, display_name)
# results_subdir is relative to the parent of --results_dir
COLORIST_METHODS = [
    ("color_space", "rgb", "mean_std", "rgb-direct"),
    ("color_space", "lab", "mean_std", "lab-direct"),
    ("color_space_advanced", "lab", "regional_sw0.2_rch0-1-2",
     "lab-regional"),
]

# Default metrics to report
DEFAULT_METRICS = [
    "fid",
    "wasserstein_distance",
    "color_moment_distance",
    "lpips",
    "ssim",
    "edge_similarity_ldc",
    "artfid",
]

# Metric display names and formatting (lower better or higher better)
METRIC_CONFIG = {
    # Combined / Perceptual
    "artfid": {"name": "ArtFID $\\downarrow$", "format": "{:.2f}"},

    # Structure / Content
    "lpips": {"name": "LPIPS $\\downarrow$", "format": "{:.2f}"},
    "ssim": {"name": "SSIM $\\uparrow$", "format": "{:.2f}"},
    "luminance_ssim": {"name": "L-SSIM $\\uparrow$", "format": "{:.2f}"},
    "edge_similarity_ldc": {"name": "Edge SSIM $\\uparrow$", "format": "{:.2f}"},
    "edge_fom": {"name": "Edge FOM $\\uparrow$", "format": "{:.2f}"},
    "edge_hausdorff": {"name": "Edge Haus. $\\downarrow$", "format": "{:.2f}"},
    "depth_consistency_depthanything_v2_large": {"name": "Depth Spearman $\\uparrow$",
                                                 "format": "{:.2f}"},
    "depth_mae": {"name": "Depth MAE $\\downarrow$", "format": "{:.2f}"},
    "depth_ssim": {"name": "Depth SSIM $\\uparrow$", "format": "{:.2f}"},

    # Color / Style
    "fid": {"name": "FID $\\downarrow$", "format": "{:.2f}"},
    "histogram_intersection": {"name": "Hist. Int. $\\uparrow$", "format": "{:.2f}"},
    "wasserstein_distance": {"name": "W. Dist. $\\downarrow$", "format": "{:.2f}"},
    "kl_divergence": {"name": "KL Div. $\\downarrow$", "format": "{:.2f}"},
    "js_divergence": {"name": "JS Div. $\\downarrow$", "format": "{:.2f}"},
    "chi_square": {"name": "Chi-Square $\\downarrow$", "format": "{:.2f}"},
    "color_moment_distance": {"name": "Color Mom. $\\downarrow$", "format": "{:.2f}"},
    "gatys_style_loss": {"name": "Style Loss $\\downarrow$", "format": "{:.2f}"},
}

# Classification of metrics into categories
METRIC_CATEGORIES = {
    "color": [
        "fid", "histogram_intersection", "wasserstein_distance", "kl_divergence",
        "js_divergence", "color_moment_distance", "gatys_style_loss"
    ],
    "structure": [
        "ssim", "luminance_ssim", "lpips", "edge_similarity_ldc",
        "edge_fom", "edge_hausdorff", "depth_consistency_depthanything_v2_large",
        "depth_mae", "depth_ssim"
    ],
    "combined": [
        "artfid"
    ]
}


def get_metric_category(metric_name: str) -> str:
    """Determine the category of a metric."""
    for category, metrics in METRIC_CATEGORIES.items():
        if metric_name in metrics:
            return category
    return "other"


def _load_single_metrics_file(
    metrics_file: Path, split: str,
) -> Dict:
    """Load a single metrics JSON file and return the split data."""
    if not metrics_file.exists():
        return None
    try:
        with open(metrics_file, 'r') as f:
            data = json.load(f)
        if "metrics" not in data or split not in data["metrics"]:
            return None
        return data["metrics"][split]
    except Exception:
        return None


def load_metrics(results_dir: Path, dataset_name: str,
                 split: str = "test-test") -> Dict:
    """
    Load metrics for a specific dataset.

    Merges metrics_virgo.json (base) with metrics.json (override).
    If a method appears in both files, the metrics.json entry is used.
    """
    dataset_dir_name = f"{dataset_name}-{dataset_name}_pairwise"
    dataset_path = results_dir / dataset_dir_name

    primary = _load_single_metrics_file(
        dataset_path / "metrics.json", split,
    )
    virgo = _load_single_metrics_file(
        dataset_path / "metrics_virgo.json", split,
    )

    if primary is None and virgo is None:
        print(
            f"Warning: No metrics files found for "
            f"{dataset_name} at {dataset_path}"
        )
        return None

    # Start from virgo (base), override with primary
    merged: Dict = {}
    if virgo is not None:
        merged.update(virgo)
    if primary is not None:
        merged.update(primary)  # same-key entries overridden

    return merged if merged else None


def load_colorist_metrics(
    results_base: Path,
    dataset_name: str,
    split: str = "train-train",
) -> Dict[str, Dict[str, List[float]]]:
    """
    Load colorist method metrics from color_space / color_space_advanced.

    Returns:
        {display_name: {metric_name: [values]}}
    """
    result: Dict[str, Dict[str, List[float]]] = {}

    for subdir, color_space, strategy_key, display_name in COLORIST_METHODS:
        dir_name = f"{dataset_name}-{dataset_name}_pairwise"
        metrics_file = results_base / subdir / dir_name / "metrics.json"

        if not metrics_file.exists():
            continue

        try:
            with open(metrics_file, 'r') as f:
                data = json.load(f)

            split_data = data.get("metrics", {}).get(split, {})
            cs_data = split_data.get(color_space, {})
            strat_data = cs_data.get(strategy_key, {})

            if strat_data:
                result[display_name] = strat_data
        except Exception as e:
            print(
                f"Warning: Error loading colorist {display_name} "
                f"for {dataset_name}: {e}"
            )

    return result


def aggregate_stats(values: List[float]) -> Tuple[float, float]:
    """Compute mean and std."""
    if not values:
        return np.nan, np.nan
    return np.mean(values), np.std(values)


def generate_latex_table(
    data: Dict[str, Dict[str, Tuple[float, float]]],
    metrics: List[str],
    caption: str,
    label: str
) -> str:
    """Generate a LaTeX table with grouped columns."""
    if not data:
        return "% No data available"

    methods = sorted(data.keys())

    # Sort metrics into categories
    # Order: Structure | Color | Combined | Other
    category_order = ["structure", "color", "combined", "other"]

    metric_groups = {cat: [] for cat in category_order}

    for m in metrics:
        cat = get_metric_category(m)
        if cat in metric_groups:
            metric_groups[cat].append(m)
        else:
            metric_groups["other"].append(m)

    # Flatten sorted metrics list for data rows
    sorted_metrics = []
    active_groups = []

    for cat in category_order:
        if metric_groups[cat]:
            sorted_metrics.extend(metric_groups[cat])
            # Store tuple (Category Display Name, count)
            display_name = {
                "structure": "Structure Consistency",
                "color": "Color Consistency",
                "combined": "Combined Metrics",
                "other": "Other"
            }.get(cat, cat.title())
            active_groups.append((display_name, len(metric_groups[cat])))

    # Header
    latex = "\\begin{table*}[t]\n"
    latex += "\\centering\n"
    latex += "\\caption{" + caption + "}\n"
    latex += "\\label{" + label + "}\n"
    latex += "\\resizebox{\\textwidth}{!}{\n"

    # Column definition
    # l | c... (structure) | c... (color) ...
    col_def = "l"
    for _, count in active_groups:
        col_def += "|" + "c" * count

    latex += "\\begin{tabular}{" + col_def + "}\n"
    latex += "\\toprule\n"

    # 1. Super-header row (Categories)
    # Start with empty cell for "Method" placeholder (handled in next row if not
    # multirow) or just use empty & ...
    # Standard clean booktabs look:
    # & \multicolumn{N}{c}{Category} & ...
    header1_parts = []
    cmidrules = []

    current_col = 2  # Column 1 is Method

    for name, count in active_groups:
        header1_parts.append(f"\\multicolumn{{{count}}}{{c}}{{\\textbf{{{name}}}}}")
        # Add cmidrule
        end_col = current_col + count - 1
        cmidrules.append(f"\\cmidrule(lr){{{current_col}-{end_col}}}")
        current_col += count

    if header1_parts:
        latex += " & " + " & ".join(header1_parts) + " \\\\\n"
        latex += " ".join(cmidrules) + "\n"

    # 2. Metric Names row
    row2 = ["Method"] + [METRIC_CONFIG.get(m, {"name": m})["name"]
                         for m in sorted_metrics]
    latex += " & ".join(row2) + " \\\\\n"
    latex += "\\midrule\n"

    # Data rows
    for method in methods:
        row = [method]
        for metric in sorted_metrics:
            if metric in data[method]:
                mean, std = data[method][metric]
                if np.isnan(mean):
                    row.append("-")
                else:
                    fmt = METRIC_CONFIG.get(metric, {}).get("format", "{:.3f}")
                    # Construct string like 0.123 \pm 0.001
                    val_str = f"${fmt.format(mean)} \\pm {fmt.format(std)}$"
                    row.append(val_str)
            else:
                row.append("-")
        latex += " & ".join(row) + " \\\\\n"

    latex += "\\bottomrule\n"
    latex += "\\end{tabular}\n"
    latex += "}\n"
    latex += "\\end{table*}"

    return latex


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters."""
    text = text.replace('_', '\\_')
    text = text.replace('%', '\\%')
    text = text.replace('&', '\\&')
    return text


def generate_combined_group_tables(
    medmnist_agg: Dict[str, Dict[str, Tuple[float, float]]],
    other_per_dataset: Dict[
        str, Dict[str, Dict[str, Tuple[float, float]]]
    ],
    eval_metrics: List[str],
    split: str,
) -> Dict[str, str]:
    """
    Generate one LaTeX table per metric.

    Columns: Method | MedMNIST (avg) | dataset_1 | dataset_2 | ...

    Args:
        medmnist_agg:     {method: {metric: (mean, std)}}
        other_per_dataset: {dataset: {method: {metric: (mean, std)}}}
        eval_metrics:      list of metric names to produce tables for
        split:             split label for caption

    Returns:
        {metric_name: latex_string}
    """
    # Collect all methods across MedMNIST and every Other dataset
    all_methods_set: set = set(medmnist_agg.keys())
    other_datasets = list(other_per_dataset.keys())
    for ds_data in other_per_dataset.values():
        all_methods_set.update(ds_data.keys())
    all_methods = sorted(all_methods_set)

    if not all_methods:
        return {
            m: f"% No data for combined table ({m})"
            for m in eval_metrics
        }

    # Column definitions: MedMNIST (averaged) + one per Other dataset
    col_names = ["MedMNIST (avg)"] + [
        escape_latex(ds) for ds in other_datasets
    ]
    n_cols = len(col_names)

    tables: Dict[str, str] = {}
    for metric in eval_metrics:
        display = METRIC_CONFIG.get(
            metric, {"name": metric}
        )["name"]
        fmt = METRIC_CONFIG.get(
            metric, {}
        ).get("format", "{:.3f}")

        col_spec = "l" + "|c" * n_cols

        caption = (
            f"{display} \\textemdash\\ combined color transfer "
            f"evaluation ({escape_latex(split)}). "
            f"MedMNIST column: mean $\\pm$ std over "
            f"{len(MEDMNIST_DATASETS)} datasets. "
            f"Other columns: mean $\\pm$ std over seeds "
            f"for each dataset individually."
        )
        label = f"tab:color_transfer_combined_{metric}"

        latex = "\\begin{table*}[t]\n"
        latex += "\\centering\n"
        latex += f"\\caption{{{caption}}}\n"
        latex += f"\\label{{{label}}}\n"
        latex += "\\resizebox{\\textwidth}{!}{\n"
        latex += f"\\begin{{tabular}}{{{col_spec}}}\n"
        latex += "\\toprule\n"

        # Header row
        header = "\\textbf{Method}"
        for cname in col_names:
            header += f" & \\textbf{{{cname}}}"
        latex += header + " \\\\\n"
        latex += "\\midrule\n"

        # Data rows
        for method in all_methods:
            row = [escape_latex(method)]

            # MedMNIST averaged column
            if (
                method in medmnist_agg
                and metric in medmnist_agg[method]
            ):
                mean, std = medmnist_agg[method][metric]
                if np.isnan(mean):
                    row.append("-")
                else:
                    row.append(
                        f"${fmt.format(mean)}"
                        f" \\pm {fmt.format(std)}$"
                    )
            else:
                row.append("-")

            # Individual Other dataset columns
            for ds in other_datasets:
                ds_data = other_per_dataset[ds]
                if (
                    method in ds_data
                    and metric in ds_data[method]
                ):
                    mean, std = ds_data[method][metric]
                    if np.isnan(mean):
                        row.append("-")
                    else:
                        row.append(
                            f"${fmt.format(mean)}"
                            f" \\pm {fmt.format(std)}$"
                        )
                else:
                    row.append("-")

            latex += " & ".join(row) + " \\\\\n"

        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "}\n"
        latex += "\\end{table*}"

        tables[metric] = latex

    return tables


def generate_per_dataset_tables(
    per_dataset: Dict[str, Dict[str, Dict[str, Tuple[float, float]]]],
    eval_metrics: List[str],
    split: str,
    file_prefix: str = "curated",
) -> Dict[str, str]:
    """
    Generate one LaTeX table per metric with one column per dataset.

    Args:
        per_dataset: {dataset: {method: {metric: (mean, std)}}}
        eval_metrics: list of metric names to produce tables for
        split:        split label for caption
        file_prefix:  prefix used for the label

    Returns:
        {metric_name: latex_string}
    """
    datasets = list(per_dataset.keys())
    # Collect all methods
    all_methods_set: set = set()
    for ds_data in per_dataset.values():
        all_methods_set.update(ds_data.keys())
    all_methods = sorted(all_methods_set)

    if not all_methods:
        return {
            m: f"% No data for {file_prefix} table ({m})"
            for m in eval_metrics
        }

    col_names = [escape_latex(ds) for ds in datasets]
    n_cols = len(col_names)

    tables: Dict[str, str] = {}
    for metric in eval_metrics:
        display = METRIC_CONFIG.get(
            metric, {"name": metric}
        )["name"]
        fmt = METRIC_CONFIG.get(
            metric, {}
        ).get("format", "{:.3f}")

        col_spec = "l" + "|c" * n_cols

        caption = (
            f"{display} \\textemdash\\ color transfer "
            f"evaluation ({escape_latex(split)}). "
            f"Each column: mean $\\pm$ std over seeds."
        )
        label = f"tab:{file_prefix}_{metric}"

        latex = "\\begin{table*}[t]\n"
        latex += "\\centering\n"
        latex += f"\\caption{{{caption}}}\n"
        latex += f"\\label{{{label}}}\n"
        latex += "\\resizebox{\\textwidth}{!}{\n"
        latex += f"\\begin{{tabular}}{{{col_spec}}}\n"
        latex += "\\toprule\n"

        header = "\\textbf{Method}"
        for cname in col_names:
            header += f" & \\textbf{{{cname}}}"
        latex += header + " \\\\\n"
        latex += "\\midrule\n"

        for method in all_methods:
            row = [escape_latex(method)]
            for ds in datasets:
                ds_data = per_dataset[ds]
                if (
                    method in ds_data
                    and metric in ds_data[method]
                ):
                    mean, std = ds_data[method][metric]
                    if np.isnan(mean):
                        row.append("-")
                    else:
                        row.append(
                            f"${fmt.format(mean)}"
                            f" \\pm {fmt.format(std)}$"
                        )
                else:
                    row.append("-")
            latex += " & ".join(row) + " \\\\\n"

        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "}\n"
        latex += "\\end{table*}"

        tables[metric] = latex

    return tables


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from color "
                                     "transfer results.")
    parser.add_argument("--results_dir", type=str,
                        default="/data/local/colorist/results/color_transfer",
                        help="Root directory containing result subdirectories.")
    parser.add_argument("--output_dir", type=str,
                        default="/data/local/colorist/results/color_transfer/tables",
                        help="Directory to save LaTeX tables.")
    parser.add_argument("--split", type=str, default="test-test",
                        help="Dataset split to evaluate (e.g., test-test, val-val).")
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS,
                        help="List of metrics to include in the table.")

    args = parser.parse_args()

    results_path = Path(args.results_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Base results directory (parent of --results_dir) for colorist paths
    results_base = results_path.parent

    # Global accumulator for average across ALL datasets (MedMNIST + Other)
    # Structure: {method: {metric: [per-dataset mean values]}}
    all_datasets_data: Dict[str, Dict[str, List[float]]] = {}
    all_datasets_std: Dict[str, Dict[str, List[float]]] = {}
    all_dataset_count = 0

    # 1. Process MedMNIST Average
    print("Processing MedMNIST datasets for average table...")
    medmnist_aggregation = {}  # method -> metric -> list of (mean, std) tuples
    medmnist_colored_aggregation = {}  # For colored datasets only
    medmnist_grayscale_aggregation = {}  # For grayscale datasets only

    for dataset in MEDMNIST_DATASETS:
        dataset_metrics = load_metrics(results_path, dataset, args.split)
        if dataset_metrics is None:
            dataset_metrics = {}

        # Merge colorist method metrics
        colorist_metrics = load_colorist_metrics(
            results_base, dataset, args.split
        )
        dataset_metrics.update(colorist_metrics)

        if dataset_metrics:
            # Prepare data for individual table
            individual_data = {}

            for method, metrics_dict in dataset_metrics.items():
                individual_data[method] = {}

                # Initialize method in aggregation if needed
                if method not in medmnist_aggregation:
                    medmnist_aggregation[method] = {}

                for metric_name in args.metrics:
                    if metric_name in metrics_dict:
                        values = metrics_dict[metric_name]
                        # Clean None values if any
                        values = [v for v in values if v is not None]

                        mean, std = aggregate_stats(values)
                        individual_data[method][metric_name] = (mean, std)

                        # Add to aggregation
                        if metric_name not in medmnist_aggregation[method]:
                            medmnist_aggregation[method][metric_name] = []
                        medmnist_aggregation[method][metric_name].append(mean)

                        # Add to colored aggregation if applicable
                        if dataset in MEDMNIST_COLORED:
                            if method not in medmnist_colored_aggregation:
                                medmnist_colored_aggregation[method] = {}
                            if metric_name not in medmnist_colored_aggregation[method]:
                                medmnist_colored_aggregation[method][metric_name] = []
                            medmnist_colored_aggregation[method][metric_name].append(mean)

                        # Add to grayscale aggregation if applicable
                        if dataset in MEDMNIST_GRAYSCALE:
                            if method not in medmnist_grayscale_aggregation:
                                medmnist_grayscale_aggregation[method] = {}
                            if metric_name not in medmnist_grayscale_aggregation[method]:
                                medmnist_grayscale_aggregation[method][metric_name] = []
                            medmnist_grayscale_aggregation[method][metric_name].append(mean)

                        # Add to global (all datasets) aggregation
                        if method not in all_datasets_data:
                            all_datasets_data[method] = {}
                            all_datasets_std[method] = {}
                        if metric_name not in all_datasets_data[method]:
                            all_datasets_data[method][metric_name] = []
                            all_datasets_std[method][metric_name] = []
                        if not np.isnan(mean):
                            all_datasets_data[method][metric_name].append(mean)
                            all_datasets_std[method][metric_name].append(std)

            all_dataset_count += 1

            # Save individual table
            caption = f"Quantitative results on {dataset} ({args.split}). Mean $\\pm$ Standard Deviation."
            label = f"tab:{dataset}_{args.split}"
            latex_content = generate_latex_table(individual_data, args.metrics,
                                                 caption, label)

            out_file = output_path / f"{dataset}_{args.split}.tex"
            with open(out_file, 'w') as f:
                f.write(latex_content)
            print(f"Saved table for {dataset} to {out_file}")

    # 2. Compute and Save Average MedMNIST Table
    avg_medmnist_data = {}
    for method, metrics_dict in medmnist_aggregation.items():
        avg_medmnist_data[method] = {}
        for metric_name, means_list in metrics_dict.items():
            # Filter NaNs
            means_list = [m for m in means_list if not np.isnan(m)]
            # Compute mean and std of the means across datasets
            if means_list:
                # Meta-Mean and Meta-Std (std of the means across datasets)
                avg_medmnist_data[method][metric_name] = (np.mean(means_list),
                                                           np.std(means_list))

    if avg_medmnist_data:
        caption = f"Average Quantitative results across all MedMNIST datasets ({args.split}). Mean $\\pm$ Standard Deviation of dataset means."
        label = f"tab:medmnist_avg_{args.split}"
        latex_content = generate_latex_table(avg_medmnist_data, args.metrics, caption,
                                             label)

        out_file = output_path / f"medmnist_average_{args.split}.tex"
        with open(out_file, 'w') as f:
            f.write(latex_content)
        print(f"Saved MedMNIST average table to {out_file}")
    else:
        print("No MedMNIST data found to aggregate.")

    # 2b. Compute and Save Average Colored MedMNIST Table
    avg_colored_data = {}
    for method, metrics_dict in medmnist_colored_aggregation.items():
        avg_colored_data[method] = {}
        for metric_name, means_list in metrics_dict.items():
            means_list = [m for m in means_list if not np.isnan(m)]
            if means_list:
                avg_colored_data[method][metric_name] = (np.mean(means_list),
                                                          np.std(means_list))

    if avg_colored_data:
        caption = f"Average Quantitative results across colored MedMNIST datasets ({args.split}). Mean $\\pm$ Standard Deviation of dataset means."
        label = f"tab:medmnist_colored_avg_{args.split}"
        latex_content = generate_latex_table(avg_colored_data, args.metrics, caption,
                                             label)

        out_file = output_path / f"medmnist_colored_average_{args.split}.tex"
        with open(out_file, 'w') as f:
            f.write(latex_content)
        print(f"Saved colored MedMNIST average table to {out_file}")
    else:
        print("No colored MedMNIST data found to aggregate.")

    # 2c. Compute and Save Average Grayscale MedMNIST Table
    avg_grayscale_data = {}
    for method, metrics_dict in medmnist_grayscale_aggregation.items():
        avg_grayscale_data[method] = {}
        for metric_name, means_list in metrics_dict.items():
            means_list = [m for m in means_list if not np.isnan(m)]
            if means_list:
                avg_grayscale_data[method][metric_name] = (np.mean(means_list),
                                                            np.std(means_list))

    if avg_grayscale_data:
        caption = f"Average Quantitative results across grayscale MedMNIST datasets ({args.split}). Mean $\\pm$ Standard Deviation of dataset means."
        label = f"tab:medmnist_grayscale_avg_{args.split}"
        latex_content = generate_latex_table(avg_grayscale_data, args.metrics, caption,
                                             label)

        out_file = output_path / f"medmnist_grayscale_average_{args.split}.tex"
        with open(out_file, 'w') as f:
            f.write(latex_content)
        print(f"Saved grayscale MedMNIST average table to {out_file}")
    else:
        print("No grayscale MedMNIST data found to aggregate.")

    # 3. Process any other datasets found in the directory? (Non-MedMNIST)
    print("Scanning for other datasets...")
    # Get all subdirectories matching pattern
    all_subdirs = [d for d in results_path.iterdir() if d.is_dir()
                   and "_pairwise" in d.name]

    for subdir in all_subdirs:
        # Extract dataset name. Assuming format [DATASET]-[DATASET]_pairwise
        parts = subdir.name.replace("_pairwise", "").split("-")
        if len(parts) == 2 and parts[0] == parts[1]:
            dataset_name = parts[0]

            # Skip if already processed as part of MedMNIST loop
            # (to avoid duplicate work/logging)
            if dataset_name in MEDMNIST_DATASETS:
                continue

            print(f"Processing {dataset_name}...")
            dataset_metrics = load_metrics(results_path, dataset_name, args.split)
            if dataset_metrics is None:
                dataset_metrics = {}

            # Merge colorist method metrics
            colorist_metrics = load_colorist_metrics(
                results_base, dataset_name, args.split
            )
            dataset_metrics.update(colorist_metrics)

            if dataset_metrics:
                individual_data = {}
                for method, metrics_dict in dataset_metrics.items():
                    individual_data[method] = {}
                    for metric_name in args.metrics:
                        if metric_name in metrics_dict:
                            values = metrics_dict[metric_name]
                            values = [v for v in values if v is not None]
                            individual_data[method][metric_name] = aggregate_stats(values)

                # Accumulate into global (all datasets) aggregation
                for method, m_data in individual_data.items():
                    if method not in all_datasets_data:
                        all_datasets_data[method] = {}
                        all_datasets_std[method] = {}
                    for metric_name, (mean_val, std_val) in m_data.items():
                        if metric_name not in all_datasets_data[method]:
                            all_datasets_data[method][metric_name] = []
                            all_datasets_std[method][metric_name] = []
                        if not np.isnan(mean_val):
                            all_datasets_data[method][metric_name].append(mean_val)
                            all_datasets_std[method][metric_name].append(std_val)

                all_dataset_count += 1

                caption = f"Quantitative results on {dataset_name} ({args.split}). Mean $\\pm$ Standard Deviation."
                label = f"tab:{dataset_name}_{args.split}"
                latex_content = generate_latex_table(individual_data, args.metrics, 
                                                     caption, label)

                out_file = output_path / f"{dataset_name}_{args.split}.tex"
                with open(out_file, 'w') as f:
                    f.write(latex_content)
                print(f"Saved table for {dataset_name} to {out_file}")

    # =================================================================
    # 3b. Average table across ALL datasets (MedMNIST + Other)
    # =================================================================
    if all_dataset_count > 0 and all_datasets_data:
        print(f"\nGenerating average table across {all_dataset_count} datasets...")
        avg_all_data: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for method in all_datasets_data:
            avg_all_data[method] = {}
            for metric_name in args.metrics:
                means = all_datasets_data[method].get(metric_name, [])
                stds = all_datasets_std[method].get(metric_name, [])
                if means:
                    # Average of per-dataset means; propagate uncertainty as
                    # mean of per-dataset stds (keeps the same interpretation)
                    avg_all_data[method][metric_name] = (
                        float(np.mean(means)),
                        float(np.mean(stds)),
                    )

        caption = (f"Average quantitative results across {all_dataset_count} datasets "
                   f"({args.split}). Mean $\\pm$ Standard Deviation.")
        label = f"tab:average_{args.split}"
        latex_content = generate_latex_table(avg_all_data, args.metrics, caption, label)

        out_file = output_path / f"average_{args.split}.tex"
        with open(out_file, 'w') as f:
            f.write(latex_content)
        print(f"Saved average table to {out_file}")
    else:
        print("No datasets found \u2013 skipping overall average table generation.")

    # =================================================================
    # 4. Combined MedMNIST vs Other tables (one per metric, train only)
    # =================================================================
    combined_split = "train-train"
    print(f"\nGenerating combined MedMNIST vs Other tables "
          f"(split={combined_split})...")

    # --- helper to collect per-dataset raw values including colorist ----
    def _collect_dataset_raw(
        dataset_name: str,
    ) -> Dict[str, Dict[str, List[float]]]:
        """
        Return {method: {metric: [raw_values]}} for one dataset.

        Merges reference-method data from color_transfer/ with colorist
        data from color_space/ and color_space_advanced/.
        """
        out: Dict[str, Dict[str, List[float]]] = {}

        # Reference methods
        ref_metrics = load_metrics(
            results_path, dataset_name, combined_split
        )
        if ref_metrics:
            for method, mdict in ref_metrics.items():
                out[method] = {}
                for metric_name in args.metrics:
                    if metric_name in mdict:
                        vals = [
                            v for v in mdict[metric_name]
                            if v is not None
                        ]
                        if vals:
                            out[method][metric_name] = vals

        # Colorist methods
        colorist = load_colorist_metrics(
            results_base, dataset_name, combined_split
        )
        for display_name, mdict in colorist.items():
            out[display_name] = {}
            for metric_name in args.metrics:
                if metric_name in mdict:
                    vals = [
                        v for v in mdict[metric_name]
                        if v is not None
                    ]
                    if vals:
                        out[display_name][metric_name] = vals

        return out

    # --- aggregate across dataset group --------------------------------
    def _aggregate_group(
        datasets: List[str],
    ) -> Dict[str, Dict[str, Tuple[float, float]]]:
        """
        Return {method: {metric: (mean_of_means, std_of_means)}}.
        """
        # method -> metric -> [per-dataset means]
        accum: Dict[str, Dict[str, List[float]]] = {}

        for ds in datasets:
            ds_raw = _collect_dataset_raw(ds)
            for method, mdict in ds_raw.items():
                if method not in accum:
                    accum[method] = {}
                for metric_name, vals in mdict.items():
                    mean_val = float(np.mean(vals))
                    if not np.isnan(mean_val):
                        accum.setdefault(method, {}).setdefault(
                            metric_name, []
                        ).append(mean_val)

        result: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for method, mdict in accum.items():
            result[method] = {}
            for metric_name, vals in mdict.items():
                cleaned = [v for v in vals if not np.isnan(v)]
                if cleaned:
                    result[method][metric_name] = (
                        float(np.mean(cleaned)),
                        float(np.std(cleaned)),
                    )
        return result

    medmnist_agg = _aggregate_group(MEDMNIST_DATASETS)

    # Build per-dataset stats for each Other dataset
    # {dataset: {method: {metric: (mean, std)}}}
    other_per_dataset: Dict[
        str, Dict[str, Dict[str, Tuple[float, float]]]
    ] = {}
    for ds in OTHER_DATASETS:
        ds_raw = _collect_dataset_raw(ds)
        if ds_raw:
            per_method: Dict[
                str, Dict[str, Tuple[float, float]]
            ] = {}
            for method, mdict in ds_raw.items():
                per_method[method] = {}
                for metric_name, vals in mdict.items():
                    per_method[method][metric_name] = (
                        float(np.mean(vals)),
                        float(np.std(vals)),
                    )
            other_per_dataset[ds] = per_method

    if medmnist_agg or other_per_dataset:
        metric_tables = generate_combined_group_tables(
            medmnist_agg, other_per_dataset,
            args.metrics, combined_split,
        )
        for metric_name, latex in metric_tables.items():
            out_file = (
                output_path
                / f"combined_{metric_name}_{combined_split}.tex"
            )
            with open(out_file, 'w') as f:
                f.write(latex)
            print(f"  Saved: {out_file}")
    else:
        print("  Skipping: no data for either group")

    # =================================================================
    # 5. Curated per-dataset tables (one per metric, train only)
    # =================================================================
    print(f"\nGenerating curated per-dataset tables "
          f"(split={combined_split})...")

    curated_per_dataset: Dict[
        str, Dict[str, Dict[str, Tuple[float, float]]]
    ] = {}
    for ds in CURATED_DATASETS:
        ds_raw = _collect_dataset_raw(ds)
        if ds_raw:
            per_method: Dict[
                str, Dict[str, Tuple[float, float]]
            ] = {}
            for method, mdict in ds_raw.items():
                per_method[method] = {}
                for metric_name, vals in mdict.items():
                    per_method[method][metric_name] = (
                        float(np.mean(vals)),
                        float(np.std(vals)),
                    )
            curated_per_dataset[ds] = per_method

    if curated_per_dataset:
        curated_tables = generate_per_dataset_tables(
            curated_per_dataset, args.metrics,
            combined_split, file_prefix="curated",
        )
        for metric_name, latex in curated_tables.items():
            out_file = (
                output_path
                / f"curated_{metric_name}_{combined_split}.tex"
            )
            with open(out_file, 'w') as f:
                f.write(latex)
            print(f"  Saved: {out_file}")
    else:
        print("  Skipping: no curated dataset data")

    print(f"\nAll tables saved to: {output_path}")


if __name__ == "__main__":
    main()
