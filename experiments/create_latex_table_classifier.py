"""
xAILab Bamberg
University of Bamberg

@description:
Generate LaTeX tables summarizing classifier evaluation metrics across
datasets and methods.

Reads the metrics.json produced by classifier_evaluation.py and generates:
1. Per-dataset tables: mean +/- std over seeds for each metric and split
2. Aggregate tables: mean +/- std across dataset groups
"""

import json
import re
import numpy as np
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from scipy.stats import friedmanchisquare, wilcoxon, rankdata
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =============================================================================
# Dataset Groupings
# =============================================================================
MEDMNIST_ALL = [
    "bloodmnist", "breastmnist", "chestmnist", "dermamnist", "octmnist",
    "organamnist", "organcmnist", "organsmnist", "pathmnist",
    "pneumoniamnist", "retinamnist", "tissuemnist"
]

MEDMNIST_COLORED = [
    "bloodmnist", "dermamnist", "pathmnist", "retinamnist"
]

MEDMNIST_GRAYSCALE = [
    "breastmnist", "chestmnist", "octmnist", "organamnist",
    "organcmnist", "organsmnist", "pneumoniamnist", "tissuemnist"
]

MEDMNIST_SELECTED = [
    "breastmnist", "chestmnist", "octmnist", "organamnist", "tissuemnist",
    "bloodmnist", "dermamnist", "pathmnist", "retinamnist"
]

OTHER_ALL = [
    "epistr", "camelyon17wilds", "fitzpatrick17k", "ddi", "peripheral_blood", "bone_marrow_smears_and_peripheral_blood", "retina"
]

OTHER_HISTOPATHOLOGY = [
    "epistr", "camelyon17wilds"
]

OTHER_DERMATOLOGY = [
    "fitzpatrick17k", "ddi"
]

# Aggregate groups: key -> (dataset_list, display_name)
DATASET_GROUPS = {
    "medmnist_all": (MEDMNIST_ALL, "All MedMNIST Datasets"),
    "medmnist_grayscale": (MEDMNIST_GRAYSCALE, "Grayscale MedMNIST Datasets"),
    "medmnist_colored": (MEDMNIST_COLORED, "Colored MedMNIST Datasets"),
    "medmnist_selected": (
        MEDMNIST_SELECTED, "Selected MedMNIST Datasets"
    ),
    "other_all": (OTHER_ALL, "All Other Datasets"),
    "other_histopathology": (
        OTHER_HISTOPATHOLOGY, "Histopathology Datasets"
    ),
    "other_dermatology": (OTHER_DERMATOLOGY, "Dermatology Datasets"),
}


# =============================================================================
# Metrics Configuration
# =============================================================================
EVAL_METRICS = ["accuracy", "balanced_accuracy", "auc", "ece"]

METRIC_DISPLAY = {
    "accuracy": "Accuracy $\\uparrow$",
    "balanced_accuracy": "Bal.\\ Acc.\\ $\\uparrow$",
    "auc": "AUC $\\uparrow$",
    "ece": "ECE $\\downarrow$",
}

SPLITS = ["train", "val", "test"]

DEFAULT_SEEDS = ["71397589", "133560673", "265017005"]


# =============================================================================
# Method Categories (for ordering and grouping)
# =============================================================================
BASELINE_AUGMENTATIONS = [
    "none", "aug_mix", "auto_augment", "color_jitter", "gray_scale",
    "rand_augment", "random_erasing", "random_flip", "random_resized_crop",
    "targeted_augment", "trivial_augment"
]

DOMAINBED_METHODS = [
    "ERM", "IB_ERM", "Mixup", "RSC", "SD", "SelfReg"
]

SDG_METHODS = [
    "JiGen", "ADA", "MEADA", "L2D", "ADVST", "ACVC", "CCSA", "RSDA",
    "PDEN", "MMLD", "MixStyle", "StyDeSty"
]

CATEGORY_NAMES = {
    0: "Baseline Augmentations",
    1: "Color/Style Transfer DA",
    2: "Colorist Color Transfer DA",
    3: "DomainBed DG Methods",
    4: "Single Domain Generalization",
    5: "Other Methods",
}

# Reference method for statistical comparisons
REFERENCE_METHOD = "color_transfer-rgb-direct-mean_std-30percent"

# Comparison groups: label -> list of method names
COMPARISON_GROUPS = {
    "Baseline (none)": ["none"],
    "Traditional Augmentations": [
        "aug_mix", "auto_augment", "color_jitter",
        "gray_scale", "rand_augment", "random_erasing",
        "random_flip", "random_resized_crop",
        "targeted_augment", "trivial_augment",
    ],
    "DomainBed DG": [
        "ERM", "IB_ERM", "Mixup", "RSC", "SD", "SelfReg",
    ],
}

# Metrics where higher is better (for reporting direction)
CLASSIFIER_HIGHER_IS_BETTER = [
    "accuracy", "balanced_accuracy", "auc",
]
CLASSIFIER_LOWER_IS_BETTER = ["ece"]


# =============================================================================
# Utility Functions
# =============================================================================
def escape_latex(text: str) -> str:
    """Escape LaTeX special characters in method names."""
    text = text.replace('_', '\\_')
    text = text.replace('%', '\\%')
    text = text.replace('&', '\\&')
    return text


def get_method_category(method: str) -> int:
    """
    Return a sort key for method categories.

    Order: baseline (0) -> color_transfer (1) -> colorist (2) ->
           domainbed (3) -> sdg (4) -> other (5)
    """
    if method in BASELINE_AUGMENTATIONS:
        return 0
    elif method.startswith("color_transfer-"):
        return 1
    elif method.startswith("colorist-"):
        return 2
    elif method in DOMAINBED_METHODS:
        return 3
    elif method in SDG_METHODS:
        return 4
    else:
        return 5


def sort_methods(methods: List[str]) -> List[str]:
    """Sort methods by category, then alphabetically within category."""
    return sorted(methods, key=lambda m: (get_method_category(m), m))


# =============================================================================
# Statistical Tests
# =============================================================================
def _get_per_dataset_means(
    metrics_data: dict,
    datasets: List[str],
    classifier: str,
    method: str,
    seeds: List[str],
    split: str,
    metric: str,
) -> Dict[str, float]:
    """
    Compute per-dataset mean (over seeds) for one method/metric/split.

    Returns:
        {dataset: mean_value} (only datasets with data)
    """
    result: Dict[str, float] = {}
    for dataset in datasets:
        values = []
        for seed in seeds:
            try:
                val = metrics_data["metrics"][dataset][
                    classifier
                ][method][seed][split][metric]
                if val is not None:
                    values.append(val)
            except (KeyError, TypeError):
                continue
        if values:
            result[dataset] = float(np.mean(values))
    return result


def run_classifier_statistical_tests(
    metrics_data: dict,
    datasets: List[str],
    classifier: str,
    seeds: List[str],
    split: str = "test",
    alpha: float = 0.05,
    ref_method: str = REFERENCE_METHOD,
) -> Tuple[str, str]:
    """
    Run Friedman omnibus + post-hoc Wilcoxon signed-rank tests
    with Bonferroni correction, APA-style reporting, and effect sizes.

    Friedman test: non-parametric repeated-measures ANOVA alternative.
      Reports X2(df), p-value, Kendall's W effect size.
    Wilcoxon signed-rank test: non-parametric paired t-test alternative.
      Reports W statistic, Z approximation, p-value,
      Bonferroni-corrected alpha, effect size r = |Z| / sqrt(N),
      and medians for both groups.

    For each metric and each comparison group, tests whether the
    reference method differs significantly from each competitor
    using per-dataset means as paired observations.

    Procedure per (metric, comparison group):
      1. Friedman test across ref + group members (omnibus)
      2. Post-hoc pairwise Wilcoxon signed-rank tests ref vs each
         member, using Bonferroni-corrected alpha

    Args:
        metrics_data: loaded metrics dict
        datasets: dataset list for pairing
        classifier: classifier key
        seeds: seed list
        split: split to test on
        alpha: significance level (before Bonferroni)
        ref_method: reference method key

    Returns:
        (console_report, latex_caption_suffix)
    """
    if not HAS_SCIPY:
        return (
            "scipy not installed -- skipping statistical tests",
            "",
        )

    def _wilcoxon_effect_size(
        a: np.ndarray, b: np.ndarray,
    ) -> Tuple[float, float, float, float, int]:
        """Run Wilcoxon and return (W, Z, p, r, n).

        Z is approximated from the normal distribution.
        Effect size r = |Z| / sqrt(N).
        """
        n = len(a)
        stat, p = wilcoxon(a, b)
        expected = n * (n + 1) / 4.0
        std_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = (stat - expected) / std_w if std_w > 0 else 0.0
        r = abs(z) / np.sqrt(n) if n > 0 else 0.0
        return stat, z, p, r, n

    def _kendall_w(chi2: float, n: int, k: int) -> float:
        """Kendall's W = chi2 / (N * (k - 1))."""
        denom = n * (k - 1)
        return chi2 / denom if denom > 0 else 0.0

    def _fmt_p(p: float) -> str:
        """Format p-value for console: fixed if >= 0.001, else scientific."""
        if p >= 0.001:
            return f"{p:.4f}"
        return f"{p:.2e}"

    def _fmt_p_latex(p: float) -> str:
        """Format p-value for LaTeX caption with scientific notation."""
        if p >= 0.001:
            return f"$p={p:.3f}$"
        exp = int(np.floor(np.log10(p))) if p > 0 else 0
        coeff = p / (10 ** exp) if p > 0 else 0.0
        return f"$p={coeff:.2f} \\times 10^{{{exp}}}$"

    lines: List[str] = []
    lines.append("\n" + "=" * 70)
    lines.append(
        f"CLASSIFIER STATISTICAL TESTS (ref={ref_method}, "
        f"split={split}, alpha={alpha})"
    )
    lines.append("=" * 70)

    # Collect all caption parts
    caption_parts: List[str] = []

    for metric in EVAL_METRICS:
        display = METRIC_DISPLAY.get(metric, metric)
        # Strip LaTeX from display for console
        display_clean = re.sub(
            r"\s*\$\\(up|down)arrow\$", "", display,
        ).replace("\\\\ ", " ").strip()

        lines.append(f"\n  Metric: {display_clean}")
        lines.append("  " + "-" * 50)

        # Get ref per-dataset means
        ref_means = _get_per_dataset_means(
            metrics_data, datasets, classifier,
            ref_method, seeds, split, metric,
        )
        if not ref_means:
            lines.append("    Reference method has no data.")
            continue

        metric_caption: List[str] = []

        for group_label, group_methods in COMPARISON_GROUPS.items():
            lines.append(f"\n    vs {group_label}:")

            # Filter to methods that exist and have data
            valid_methods = []
            method_means: Dict[str, Dict[str, float]] = {}
            for m in group_methods:
                mm = _get_per_dataset_means(
                    metrics_data, datasets, classifier,
                    m, seeds, split, metric,
                )
                if mm:
                    method_means[m] = mm
                    valid_methods.append(m)

            if not valid_methods:
                lines.append("      No competitor data.")
                continue

            # Find common datasets across ref + all valid methods
            common_ds = set(ref_means.keys())
            for m in valid_methods:
                common_ds &= set(method_means[m].keys())
            common_ds = sorted(common_ds)

            if len(common_ds) < 5:
                lines.append(
                    f"      Only {len(common_ds)} common "
                    f"datasets (need >= 5); skipping."
                )
                continue

            # Build arrays
            ref_arr = np.array(
                [ref_means[d] for d in common_ds]
            )

            comp_arrays: Dict[str, np.ndarray] = {}
            for m in valid_methods:
                comp_arrays[m] = np.array(
                    [method_means[m][d] for d in common_ds]
                )

            n_comparisons = len(valid_methods)
            alpha_bonf = (
                alpha / n_comparisons
                if n_comparisons > 0 else alpha
            )

            # --- Friedman test (omnibus) ---
            k_groups = len(valid_methods) + 1  # ref + competitors
            if len(valid_methods) >= 2:
                all_arrs = [ref_arr] + [
                    comp_arrays[m] for m in valid_methods
                ]
                try:
                    f_stat, f_p = friedmanchisquare(*all_arrs)
                    df = k_groups - 1
                    n_obs = len(common_ds)
                    w_k = _kendall_w(f_stat, n_obs, k_groups)
                    f_sig = f_p < alpha
                    f_tag = "*" if f_sig else "n.s."
                    lines.append(
                        f"      Friedman: X2({df})={f_stat:.2f}, "
                        f"p={_fmt_p(f_p)}, "
                        f"Kendall's W={w_k:.3f}, "
                        f"n={n_obs} ({f_tag})"
                    )
                    lines.append(
                        f"      Bonferroni-corrected alpha "
                        f"for {n_comparisons} post-hoc "
                        f"comparisons: {alpha_bonf:.4f}"
                    )
                except Exception as e:
                    lines.append(f"      Friedman: {e}")
                    f_sig = True  # proceed with pairwise anyway
            else:
                f_sig = True  # single competitor -> Wilcoxon

            # --- Post-hoc Wilcoxon signed-rank tests ---
            pairwise_results: List[
                Tuple[str, float, bool, dict]
            ] = []
            for m in valid_methods:
                b = comp_arrays[m]
                if np.allclose(ref_arr, b):
                    lines.append(
                        f"      vs {m}: identical values"
                    )
                    continue
                try:
                    w_stat, z_val, p_raw, r_eff, n_w = (
                        _wilcoxon_effect_size(ref_arr, b)
                    )
                    mdn_ref = float(np.median(ref_arr))
                    mdn_comp = float(np.median(b))
                    sig = p_raw < alpha_bonf
                    tag = "*" if sig else "n.s."
                    lines.append(
                        f"      vs {m}: "
                        f"Mdn_ref={mdn_ref:.4f}, "
                        f"Mdn_{m}={mdn_comp:.4f}, "
                        f"W={w_stat:.1f}, Z={z_val:.2f}, "
                        f"p={_fmt_p(p_raw)}, r={r_eff:.3f}, "
                        f"n={n_w} ({tag}, "
                        f"Bonf. alpha={alpha_bonf:.4f})"
                    )
                    pairwise_results.append((
                        m, p_raw, sig,
                        {"W": w_stat, "Z": z_val,
                         "r": r_eff,
                         "mdn_ref": mdn_ref,
                         "mdn_comp": mdn_comp},
                    ))
                except Exception as e:
                    lines.append(f"      vs {m}: {e}")

            # Summarise for caption
            if pairwise_results:
                any_sig = any(s for _, _, s, _ in pairwise_results)
                strs = [
                    f"vs {m} ($Z={ex['Z']:.2f}$, "
                    f"{_fmt_p_latex(p)}, $r={ex['r']:.2f}$, "
                    f"{'sig.' if s else 'n.s.'})"
                    for m, p, s, ex in pairwise_results
                ]
                summary = ", ".join(strs)
                bonf_note = (
                    f"Bonferroni $\\alpha={alpha_bonf:.4f}$"
                )
                if not any_sig:
                    metric_caption.append(
                        f"{group_label} [{bonf_note}]: "
                        f"no sig. diff. -- " + summary
                    )
                else:
                    metric_caption.append(
                        f"{group_label} [{bonf_note}]: "
                        + summary
                    )

        if metric_caption:
            caption_parts.append(
                f"{display_clean}: "
                + "; ".join(metric_caption)
            )

    # Build LaTeX caption suffix
    ref_escaped = escape_latex(ref_method)
    if caption_parts:
        caption_suffix = (
            f" Friedman test (omnibus) + Wilcoxon signed-rank "
            f"post-hoc tests with Bonferroni correction "
            f"($\\alpha={alpha}$, {split} split) "
            f"for {ref_escaped}: "
            + ". ".join(caption_parts) + "."
        )
    else:
        caption_suffix = ""

    return "\n".join(lines), caption_suffix


# =============================================================================
# Data Extraction
# =============================================================================
def get_method_seed_stats(
    metrics_data: dict,
    dataset: str,
    classifier: str,
    method: str,
    seeds: List[str],
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Compute mean and std over seeds for each metric and split.

    Returns:
        {split: {metric: (mean, std)}}
    """
    result = {}
    for split in SPLITS:
        result[split] = {}
        for metric in EVAL_METRICS:
            values = []
            for seed in seeds:
                try:
                    val = metrics_data["metrics"][dataset][classifier][
                        method
                    ][seed][split][metric]
                    if val is not None:
                        values.append(val)
                except (KeyError, TypeError):
                    continue
            if values:
                result[split][metric] = (
                    np.mean(values), np.std(values)
                )
            else:
                result[split][metric] = (np.nan, np.nan)
    return result


# =============================================================================
# Table Generation: Per-Dataset
# =============================================================================
def generate_dataset_table(
    metrics_data: dict,
    dataset: str,
    classifier: str,
    seeds: List[str],
    precision: int = 4,
) -> str:
    """
    Generate a per-dataset LaTeX table.

    Columns: Method | Accuracy (train/val/test) | Bal. Acc. (t/v/t) |
             AUC (t/v/t) | ECE (t/v/t)
    Values: mean +/- std over seeds
    """
    try:
        methods = list(
            metrics_data["metrics"][dataset][classifier].keys()
        )
    except KeyError:
        return f"% No data for {dataset}/{classifier}"

    if not methods:
        return f"% No methods found for {dataset}/{classifier}"

    methods = sort_methods(methods)

    # Collect data
    method_data = {}
    for method in methods:
        method_data[method] = get_method_seed_stats(
            metrics_data, dataset, classifier, method, seeds
        )

    fmt = f"{{:.{precision}f}}"
    n_splits = len(SPLITS)

    # Column spec: l | ccc | ccc | ccc | ccc
    col_spec = "l" + ("|" + "c" * n_splits) * len(EVAL_METRICS)

    caption = (
        f"Classifier evaluation on {escape_latex(dataset)} "
        f"({escape_latex(classifier)}). "
        f"Mean $\\pm$ Std over {len(seeds)} seeds."
    )
    label = f"tab:classifier_{dataset}"

    latex = "\\begin{table*}[t]\n"
    latex += "\\centering\n"
    latex += f"\\caption{{{caption}}}\n"
    latex += f"\\label{{{label}}}\n"
    latex += "\\resizebox{\\textwidth}{!}{\n"
    latex += f"\\begin{{tabular}}{{{col_spec}}}\n"
    latex += "\\toprule\n"

    # Super-header: metric names
    header1 = ""
    cmidrules = []
    col_idx = 2
    for metric in EVAL_METRICS:
        display = METRIC_DISPLAY.get(metric, metric)
        header1 += (
            f" & \\multicolumn{{{n_splits}}}{{c}}"
            f"{{\\textbf{{{display}}}}}"
        )
        end_col = col_idx + n_splits - 1
        cmidrules.append(f"\\cmidrule(lr){{{col_idx}-{end_col}}}")
        col_idx += n_splits
    latex += header1 + " \\\\\n"
    latex += " ".join(cmidrules) + "\n"

    # Sub-header: split names
    header2 = "\\textbf{Method}"
    for _ in EVAL_METRICS:
        for split in SPLITS:
            header2 += f" & {split}"
    latex += header2 + " \\\\\n"
    latex += "\\midrule\n"

    # Data rows with category separators
    prev_category = None
    for method in methods:
        category = get_method_category(method)
        if prev_category is not None and category != prev_category:
            latex += "\\midrule\n"
        prev_category = category

        row = [escape_latex(method)]
        for metric in EVAL_METRICS:
            for split in SPLITS:
                mean, std = method_data[method][split][metric]
                if np.isnan(mean):
                    row.append("-")
                else:
                    val = f"${fmt.format(mean)} \\pm {fmt.format(std)}$"
                    row.append(val)
        latex += " & ".join(row) + " \\\\\n"

    latex += "\\bottomrule\n"
    latex += "\\end{tabular}\n"
    latex += "}\n"
    latex += "\\end{table*}"

    return latex


# =============================================================================
# Table Generation: Aggregate across Datasets
# =============================================================================
def generate_aggregate_table(
    metrics_data: dict,
    datasets: List[str],
    classifier: str,
    seeds: List[str],
    group_name: str,
    group_display: str,
    precision: int = 4,
    test_split: str = "test",
) -> str:
    """
    Generate an aggregate table averaging metrics across a dataset group.

    For each method:
    1. Compute per-dataset mean over seeds
    2. Average those means across datasets -> (mean_of_means, std_of_means)

    Includes statistical tests comparing the reference colorist
    method against baseline, traditional augmentations, and DomainBed.
    """
    # Collect all methods across datasets in the group
    all_methods = set()
    for dataset in datasets:
        try:
            all_methods.update(
                metrics_data["metrics"][dataset][classifier].keys()
            )
        except KeyError:
            continue

    if not all_methods:
        return f"% No data for {group_name}"

    all_methods_sorted = sort_methods(list(all_methods))

    # Compute aggregated stats
    method_agg = {}
    for method in all_methods_sorted:
        method_agg[method] = {}
        has_any_data = False

        for split in SPLITS:
            method_agg[method][split] = {}
            for metric in EVAL_METRICS:
                dataset_means = []
                for dataset in datasets:
                    values = []
                    for seed in seeds:
                        try:
                            val = metrics_data["metrics"][dataset][
                                classifier
                            ][method][seed][split][metric]
                            if val is not None:
                                values.append(val)
                        except (KeyError, TypeError):
                            continue
                    if values:
                        dataset_means.append(np.mean(values))

                if dataset_means:
                    has_any_data = True
                    method_agg[method][split][metric] = (
                        np.mean(dataset_means), np.std(dataset_means)
                    )
                else:
                    method_agg[method][split][metric] = (np.nan, np.nan)

        if not has_any_data:
            del method_agg[method]

    filtered_methods = sort_methods(list(method_agg.keys()))

    if not filtered_methods:
        return f"% No valid data for {group_name}"

    fmt = f"{{:.{precision}f}}"
    n_splits = len(SPLITS)
    col_spec = "l" + ("|" + "c" * n_splits) * len(EVAL_METRICS)

    datasets_str = ", ".join([escape_latex(d) for d in datasets])
    caption = (
        f"Average classifier evaluation across {group_display} "
        f"({escape_latex(classifier)}). "
        f"Mean $\\pm$ Std of per-dataset means over "
        f"{len(seeds)} seeds. "
        f"Datasets: {datasets_str}."
    )

    # --- Statistical tests ---
    stats_report = ""
    if len(datasets) >= 5:
        report, caption_suffix = run_classifier_statistical_tests(
            metrics_data, datasets, classifier, seeds,
            split=test_split,
        )
        print(report)
        stats_report = report
        caption += caption_suffix
    else:
        print(
            f"  Skipping statistical tests for {group_name}: "
            f"only {len(datasets)} datasets (need >= 5)"
        )

    label = f"tab:classifier_avg_{group_name}"

    latex = "\\begin{table*}[t]\n"
    latex += "\\centering\n"
    latex += f"\\caption{{{caption}}}\n"
    latex += f"\\label{{{label}}}\n"
    latex += "\\resizebox{\\textwidth}{!}{\n"
    latex += f"\\begin{{tabular}}{{{col_spec}}}\n"
    latex += "\\toprule\n"

    # Super-header: metric names
    header1 = ""
    cmidrules = []
    col_idx = 2
    for metric in EVAL_METRICS:
        display = METRIC_DISPLAY.get(metric, metric)
        header1 += (
            f" & \\multicolumn{{{n_splits}}}{{c}}"
            f"{{\\textbf{{{display}}}}}"
        )
        end_col = col_idx + n_splits - 1
        cmidrules.append(f"\\cmidrule(lr){{{col_idx}-{end_col}}}")
        col_idx += n_splits
    latex += header1 + " \\\\\n"
    latex += " ".join(cmidrules) + "\n"

    # Sub-header: split names
    header2 = "\\textbf{Method}"
    for _ in EVAL_METRICS:
        for split in SPLITS:
            header2 += f" & {split}"
    latex += header2 + " \\\\\n"
    latex += "\\midrule\n"

    # Data rows with category separators
    prev_category = None
    for method in filtered_methods:
        category = get_method_category(method)
        if prev_category is not None and category != prev_category:
            latex += "\\midrule\n"
        prev_category = category

        row = [escape_latex(method)]
        for metric in EVAL_METRICS:
            for split in SPLITS:
                mean, std = method_agg[method][split][metric]
                if np.isnan(mean):
                    row.append("-")
                else:
                    val = f"${fmt.format(mean)} \\pm {fmt.format(std)}$"
                    row.append(val)
        latex += " & ".join(row) + " \\\\\n"

    latex += "\\bottomrule\n"
    latex += "\\end{tabular}\n"
    latex += "}\n"
    latex += "\\end{table*}"

    return latex, stats_report


# =============================================================================
# Table Generation: Combined MedMNIST vs Other (per metric, per split)
# =============================================================================
def generate_combined_group_tables(
    metrics_data: dict,
    medmnist_datasets: List[str],
    other_datasets: List[str],
    classifier: str,
    seeds: List[str],
    split: str,
    precision: int = 4,
) -> Dict[str, str]:
    """
    Generate one LaTeX table per metric for a single split.

    Columns: Method | MedMNIST (avg) | other_ds_1 | other_ds_2 | ...

    MedMNIST column: mean +/- std of per-dataset means over seeds.
    Other columns: mean +/- std over seeds for each dataset individually.

    Returns:
        {metric_name: latex_string}
    """
    # Collect all methods across all datasets
    all_methods: set = set()
    all_datasets = medmnist_datasets + other_datasets
    for dataset in all_datasets:
        try:
            all_methods.update(
                metrics_data["metrics"][dataset][classifier].keys()
            )
        except KeyError:
            continue

    if not all_methods:
        return {m: f"% No data for combined table ({m})"
                for m in EVAL_METRICS}

    all_methods_sorted = sort_methods(list(all_methods))

    # -----------------------------------------------------------
    # Compute MedMNIST aggregated: mean-of-means across datasets
    # {method: {metric: (mean_of_means, std_of_means)}}
    # -----------------------------------------------------------
    medmnist_agg: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for method in all_methods_sorted:
        medmnist_agg[method] = {}
        for metric in EVAL_METRICS:
            dataset_means = []
            for dataset in medmnist_datasets:
                values = []
                for seed in seeds:
                    try:
                        val = metrics_data["metrics"][dataset][
                            classifier
                        ][method][seed][split][metric]
                        if val is not None:
                            values.append(val)
                    except (KeyError, TypeError):
                        continue
                if values:
                    dataset_means.append(np.mean(values))
            if dataset_means:
                medmnist_agg[method][metric] = (
                    np.mean(dataset_means),
                    np.std(dataset_means),
                )
            else:
                medmnist_agg[method][metric] = (np.nan, np.nan)

    # -----------------------------------------------------------
    # Compute per Other dataset: mean +/- std over seeds
    # {dataset: {method: {metric: (mean, std)}}}
    # -----------------------------------------------------------
    other_per_ds: Dict[
        str, Dict[str, Dict[str, Tuple[float, float]]]
    ] = {}
    for dataset in other_datasets:
        other_per_ds[dataset] = {}
        for method in all_methods_sorted:
            other_per_ds[dataset][method] = {}
            for metric in EVAL_METRICS:
                values = []
                for seed in seeds:
                    try:
                        val = metrics_data["metrics"][dataset][
                            classifier
                        ][method][seed][split][metric]
                        if val is not None:
                            values.append(val)
                    except (KeyError, TypeError):
                        continue
                if values:
                    other_per_ds[dataset][method][metric] = (
                        np.mean(values), np.std(values)
                    )
                else:
                    other_per_ds[dataset][method][metric] = (
                        np.nan, np.nan
                    )

    # Filter to methods that have data in at least one column
    filtered_methods = []
    for method in all_methods_sorted:
        has_data = False
        for metric in EVAL_METRICS:
            mean, _ = medmnist_agg[method][metric]
            if not np.isnan(mean):
                has_data = True
                break
            for dataset in other_datasets:
                mean, _ = other_per_ds[dataset][method][metric]
                if not np.isnan(mean):
                    has_data = True
                    break
            if has_data:
                break
        if has_data:
            filtered_methods.append(method)

    if not filtered_methods:
        return {m: f"% No valid data for combined table ({m})"
                for m in EVAL_METRICS}

    fmt = f"{{:.{precision}f}}"

    # Column names: MedMNIST (avg) + each Other dataset
    col_names = ["MedMNIST (avg)"] + [
        escape_latex(ds) for ds in other_datasets
    ]
    n_cols = len(col_names)

    # Build one table per metric
    tables: Dict[str, str] = {}
    for metric in EVAL_METRICS:
        display = METRIC_DISPLAY.get(metric, metric)

        col_spec = "l" + "|c" * n_cols

        caption = (
            f"{display} \\textemdash\\ combined classifier "
            f"evaluation ({escape_latex(split)} split, "
            f"{escape_latex(classifier)}). "
            f"MedMNIST column: mean $\\pm$ std of "
            f"per-dataset means over {len(seeds)} seeds "
            f"({len(medmnist_datasets)} datasets). "
            f"Other columns: mean $\\pm$ std over seeds."
        )
        label = f"tab:classifier_combined_{metric}_{split}"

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

        # Data rows with category separators
        prev_category = None
        for method in filtered_methods:
            category = get_method_category(method)
            if prev_category is not None and category != prev_category:
                latex += "\\midrule\n"
            prev_category = category

            row = [escape_latex(method)]

            # MedMNIST averaged column
            mean, std = medmnist_agg[method][metric]
            if np.isnan(mean):
                row.append("-")
            else:
                row.append(
                    f"${fmt.format(mean)}"
                    f" \\pm {fmt.format(std)}$"
                )

            # Individual Other dataset columns
            for dataset in other_datasets:
                mean, std = other_per_ds[dataset][method][metric]
                if np.isnan(mean):
                    row.append("-")
                else:
                    row.append(
                        f"${fmt.format(mean)}"
                        f" \\pm {fmt.format(std)}$"
                    )

            latex += " & ".join(row) + " \\\\\n"

        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "}\n"
        latex += "\\end{table*}"

        tables[metric] = latex

    return tables


# =============================================================================
# Main
# =============================================================================
def main():
    """Parse arguments and generate LaTeX tables."""
    parser = argparse.ArgumentParser(
        description="Generate LaTeX tables from classifier evaluation "
                    "results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--metrics_file", type=str, required=True,
        help="Path to metrics.json from classifier evaluation."
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory to save LaTeX tables."
    )
    parser.add_argument(
        "--classifier", type=str, default="densenet121",
        help="Classifier architecture to report on."
    )
    parser.add_argument(
        "--seeds", type=str, nargs="+", default=DEFAULT_SEEDS,
        help="Seeds used during training."
    )
    parser.add_argument(
        "--precision", type=int, default=4,
        help="Number of decimal places for metric values."
    )

    args = parser.parse_args()

    # Load metrics
    metrics_path = Path(args.metrics_file)
    if not metrics_path.exists():
        print(f"Error: Metrics file not found: {metrics_path}")
        return

    with open(metrics_path, 'r') as f:
        metrics_data = json.load(f)

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1. Per-dataset tables
    # =========================================================================
    print("Generating per-dataset tables...")

    available_datasets = list(metrics_data.get("metrics", {}).keys())

    for dataset in available_datasets:
        if args.classifier not in metrics_data["metrics"].get(dataset, {}):
            print(f"  Skipping {dataset}: no data for {args.classifier}")
            continue

        latex = generate_dataset_table(
            metrics_data, dataset, args.classifier,
            args.seeds, args.precision
        )

        out_file = output_path / f"classifier_{dataset}.tex"
        with open(out_file, 'w') as f:
            f.write(latex)
        print(f"  Saved: {out_file}")

    # =========================================================================
    # 2. Aggregate tables
    # =========================================================================
    print("\nGenerating aggregate tables...")

    for group_key, (group_datasets, group_display) in DATASET_GROUPS.items():
        # Filter to datasets that have data
        available = [
            d for d in group_datasets if d in available_datasets
        ]

        if not available:
            print(
                f"  Skipping {group_key}: no datasets with data"
            )
            continue

        latex, stats_report = generate_aggregate_table(
            metrics_data, available, args.classifier, args.seeds,
            group_key, group_display, args.precision
        )

        out_file = output_path / f"classifier_avg_{group_key}.tex"
        with open(out_file, 'w') as f:
            f.write(latex)
        print(f"  Saved: {out_file}")

        if stats_report:
            stats_file = output_path / f"classifier_avg_{group_key}_stats.txt"
            with open(stats_file, 'w') as f:
                f.write(stats_report)
            print(f"  Stats: {stats_file}")

    # =========================================================================
    # 3. Combined MedMNIST vs Other tables (per metric, per split)
    # =========================================================================
    combined_splits = ["train", "val", "test"]
    print("\nGenerating combined MedMNIST vs Other tables...")

    medmnist_available = [
        d for d in MEDMNIST_ALL if d in available_datasets
    ]
    other_available = [
        d for d in OTHER_ALL if d in available_datasets
    ]

    if medmnist_available or other_available:
        for c_split in combined_splits:
            print(f"  Split: {c_split}")
            metric_tables = generate_combined_group_tables(
                metrics_data,
                medmnist_datasets=medmnist_available,
                other_datasets=other_available,
                classifier=args.classifier,
                seeds=args.seeds,
                split=c_split,
                precision=args.precision,
            )

            for metric_name, latex in metric_tables.items():
                out_file = (
                    output_path
                    / f"classifier_combined_{metric_name}_{c_split}.tex"
                )
                with open(out_file, 'w') as f:
                    f.write(latex)
                print(f"    Saved: {out_file}")
    else:
        print("  Skipping: no data for either group")

    print(f"\nAll tables saved to: {output_path}")


if __name__ == "__main__":
    main()
