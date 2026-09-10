"""
xAILab Bamberg
University of Bamberg

@description:
Generate LaTeX tables summarizing color space evaluation metrics across multiple
datasets and methods. Handles nested structure where each color space method
contains sub-methods (e.g., rgb -> mean_std, histogram_matching, etc.).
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


def load_metrics(results_dir: Path, dataset_name: str,
                 split: str = "test-test") -> Dict:
    """
    Load metrics for a specific dataset.
    
    Returns a nested dict: color_space -> sub_method -> metric_name -> [values]
    """
    # Pattern: [DATASETNAME]-[DATASETNAME]_pairwise
    dataset_dir_name = f"{dataset_name}-{dataset_name}_pairwise"
    dataset_path = results_dir / dataset_dir_name
    metrics_file = dataset_path / "metrics.json"

    if not metrics_file.exists():
        print(f"Warning: Metrics file not found for {dataset_name} at {metrics_file}")
        return None

    try:
        with open(metrics_file, 'r') as f:
            data = json.load(f)

        if "metrics" not in data or split not in data["metrics"]:
            print(f"Warning: Split {split} not found in metrics for {dataset_name}")
            return None

        return data["metrics"][split]

    except Exception as e:
        print(f"Error loading metrics for {dataset_name}: {e}")
        return None


def aggregate_stats(values: List[float]) -> Tuple[float, float]:
    """Compute mean and std."""
    if not values:
        return np.nan, np.nan
    return np.mean(values), np.std(values)


def format_method_name(color_space: str, sub_method: str) -> str:
    """
    Format the combined method name for display.
    
    Args:
        color_space: The color space name (e.g., 'rgb', 'lab', 'hsv')
        sub_method: The sub-method name (e.g., 'mean_std', 'histogram_matching')
    
    Returns:
        Formatted display name
    """
    # Capitalize color space
    cs_display = color_space.upper()
    
    # Format sub-method (replace underscores, title case)
    sm_display = sub_method.replace("_", " ").title()
    
    return f"{cs_display} ({sm_display})"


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


def process_dataset_metrics(
    dataset_metrics: Dict,
    metrics_to_extract: List[str]
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Process the nested color space metrics structure.
    
    Args:
        dataset_metrics: Dict with structure color_space -> sub_method -> metric -> [values]
        metrics_to_extract: List of metric names to include
    
    Returns:
        Dict with structure "ColorSpace (SubMethod)" -> metric -> (mean, std)
    """
    processed_data = {}
    
    for color_space, sub_methods in dataset_metrics.items():
        if not isinstance(sub_methods, dict):
            continue
            
        for sub_method, metrics_dict in sub_methods.items():
            if not isinstance(metrics_dict, dict):
                continue
            
            # Create combined method name
            method_name = format_method_name(color_space, sub_method)
            processed_data[method_name] = {}
            
            for metric_name in metrics_to_extract:
                if metric_name in metrics_dict:
                    values = metrics_dict[metric_name]
                    # Clean None values if any
                    if isinstance(values, list):
                        values = [v for v in values if v is not None]
                        mean, std = aggregate_stats(values)
                        processed_data[method_name][metric_name] = (mean, std)
    
    return processed_data


def parse_method_name(
    method_name: str,
) -> Tuple[str, str]:
    """Parse 'COLORSPACE (SubMethod)' -> (color_space, sub_method)."""
    m = re.match(r"^(.+?)\s*\((.+)\)$", method_name)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return method_name, ""


def run_statistical_tests(
    per_ds: Dict[str, Dict[str, Dict[str, float]]],
    metrics: List[str],
    datasets: List[str],
    ref_cs: str = "RGB",
    ref_sm: str = "Mean Std",
    alpha: float = 0.05,
    primary_metric: str = "artfid",
) -> Tuple[str, str]:
    """
    Run Friedman omnibus + post-hoc Wilcoxon signed-rank tests
    with Bonferroni correction, APA-style reporting, and effect sizes.

    Friedman test: non-parametric repeated-measures ANOVA alternative.
      Reports chi2(df), p-value, Kendall's W effect size.
    Wilcoxon signed-rank test: non-parametric paired t-test alternative.
      Reports W statistic, Z approximation, p-value (Bonferroni-corrected),
      effect size r = |Z| / sqrt(N), and medians.

    Comparisons:
      1. Color spaces: Friedman across all color spaces (per matching
         method, per metric), then pairwise Wilcoxon ref_cs vs others
      2. Matching methods: Friedman across all matching methods (per
         color space, per metric), then pairwise Wilcoxon ref_sm vs others

    Args:
        per_ds: {method_name: {metric: {dataset: mean}}}
        metrics: metrics to test
        datasets: dataset list (for pairing scope)
        ref_cs: reference color space (default RGB)
        ref_sm: reference matching method (default Mean Std)
        alpha: significance level (before Bonferroni)
        primary_metric: metric used in caption summary

    Returns:
        (console_report, latex_caption_suffix)
    """
    if not HAS_SCIPY:
        return (
            "scipy not installed -- skipping statistical tests",
            "",
        )

    # Build (color_space, sub_method) -> method_name lookup
    cs_sm_map: Dict[Tuple[str, str], str] = {}
    for name in per_ds:
        cs, sm = parse_method_name(name)
        if cs and sm:
            cs_sm_map[(cs, sm)] = name

    color_spaces = sorted({cs for cs, _ in cs_sm_map})
    sub_methods = sorted({sm for _, sm in cs_sm_map})
    ds_set = set(datasets)

    def _paired(
        ma: str, mb: str, metric: str,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Get paired arrays for two methods on common datasets."""
        da = per_ds.get(ma, {}).get(metric, {})
        db = per_ds.get(mb, {}).get(metric, {})
        common = sorted((set(da) & set(db)) & ds_set)
        if not common:
            return np.array([]), np.array([]), 0
        a = np.array([da[d] for d in common])
        b = np.array([db[d] for d in common])
        ok = ~(np.isnan(a) | np.isnan(b))
        return a[ok], b[ok], int(ok.sum())

    def _wilcoxon_effect_size(
        a: np.ndarray, b: np.ndarray,
    ) -> Tuple[float, float, float, float, float]:
        """Run Wilcoxon and return (W, Z, p, r, n).

        Z is approximated from the normal distribution.
        Effect size r = |Z| / sqrt(N).
        """
        from scipy.stats import norm
        n = len(a)
        # zero_method="zsplit" rather than scipy's default "wilcox". The default
        # DISCARDS pairs whose difference is exactly zero, so p is computed on
        # fewer pairs than the n reported here, while W, Z and r below are derived
        # from the full n -- an internally inconsistent quadruple. That is not
        # hypothetical: RGB and YCbCr are exact linear transforms of one another,
        # and mean-std matching in them produced 2 bit-identical ArtFIDs across the
        # 12 MedMNIST datasets, which is how the manuscript's "p=0.846, Z=-1.10,
        # r=0.32, n=12" came to mix an n=10 p-value with n=12 statistics.
        stat, p = wilcoxon(a, b, zero_method="zsplit")
        # Z approximation: expected W under H0 = n*(n+1)/4
        # std(W) = sqrt(n*(n+1)*(2n+1)/24)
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
    # Extended result tuple:
    # (type, group, comparison, metric, p, n, significant,
    #  extra_dict)
    # extra_dict keys vary by test type
    results: List[tuple] = []

    # --- 1. Color space comparison ---
    lines.append("\n" + "=" * 70)
    lines.append(
        f"COLOR SPACE COMPARISON (ref={ref_cs}, "
        f"Friedman + Wilcoxon, alpha={alpha})"
    )
    lines.append("=" * 70)

    for sm in sub_methods:
        rk = (ref_cs, sm)
        if rk not in cs_sm_map:
            continue
        rn = cs_sm_map[rk]
        lines.append(f"\n  Sub-method: {sm}")

        # Gather all color spaces that have this sub-method
        cs_with_sm = [
            cs for cs in color_spaces if (cs, sm) in cs_sm_map
        ]

        # Only test the primary metric to keep reporting concise
        mt = primary_metric
        if True:
            # --- Friedman omnibus across color spaces ---
            k_groups = len(cs_with_sm)
            n_post_hoc = k_groups - 1  # pairwise vs ref
            alpha_bonf = alpha / n_post_hoc if n_post_hoc > 0 else alpha

            if k_groups >= 3:
                # Find common datasets across ALL color spaces
                friedman_ds = ds_set.copy()
                for cs in cs_with_sm:
                    mn = cs_sm_map[(cs, sm)]
                    d = per_ds.get(mn, {}).get(mt, {})
                    friedman_ds &= set(d.keys())
                friedman_ds = sorted(friedman_ds)

                if len(friedman_ds) >= 5:
                    arrs = []
                    for cs in cs_with_sm:
                        mn = cs_sm_map[(cs, sm)]
                        d = per_ds[mn][mt]
                        arrs.append(
                            np.array([d[dd] for dd in friedman_ds])
                        )
                    stacked = np.column_stack(arrs)
                    ok = ~np.isnan(stacked).any(axis=1)
                    n_obs = int(ok.sum())
                    if n_obs >= 5:
                        clean = stacked[ok]
                        try:
                            f_stat, f_p = friedmanchisquare(
                                *[clean[:, i]
                                  for i in range(clean.shape[1])]
                            )
                            df = k_groups - 1
                            w_k = _kendall_w(f_stat, n_obs, k_groups)
                            f_sig = f_p < alpha
                            f_tag = "*" if f_sig else "n.s."
                            cs_list = ", ".join(cs_with_sm)
                            lines.append(
                                f"    Friedman [{mt}] ({cs_list}): "
                                f"X2({df})={f_stat:.2f}, "
                                f"p={_fmt_p(f_p)}, "
                                f"W={w_k:.3f}, "
                                f"n={n_obs} ({f_tag})"
                            )
                            lines.append(
                                f"      Bonferroni-corrected alpha "
                                f"for {n_post_hoc} post-hoc "
                                f"comparisons: {alpha_bonf:.4f}"
                            )
                            results.append((
                                "cs_friedman", sm,
                                f"Friedman({cs_list})",
                                mt, f_p, n_obs, f_sig,
                                {"chi2": f_stat, "df": df,
                                 "W": w_k},
                            ))
                        except Exception as e:
                            lines.append(
                                f"    Friedman [{mt}]: {e}"
                            )
                    else:
                        lines.append(
                            f"    Friedman [{mt}]: "
                            f"<5 clean obs (skip)"
                        )

            # --- Post-hoc Wilcoxon: ref vs each other CS ---
            for cs in color_spaces:
                if cs == ref_cs:
                    continue
                ck = (cs, sm)
                if ck not in cs_sm_map:
                    continue
                cn = cs_sm_map[ck]
                a, b, n = _paired(rn, cn, mt)
                if n < 5:
                    lines.append(
                        f"    vs {cs} [{mt}]: n={n} (skip)"
                    )
                    continue
                if np.allclose(a, b):
                    lines.append(
                        f"    vs {cs} [{mt}]: identical"
                    )
                    continue
                try:
                    w_stat, z_val, p_raw, r_eff, n_w = (
                        _wilcoxon_effect_size(a, b)
                    )
                    mdn_a = float(np.median(a))
                    mdn_b = float(np.median(b))
                    # Use Bonferroni-corrected alpha
                    sig = p_raw < alpha_bonf
                    tag = "*" if sig else "n.s."
                    lines.append(
                        f"    vs {cs} [{mt}]: "
                        f"Mdn_ref={mdn_a:.4f}, "
                        f"Mdn_{cs}={mdn_b:.4f}, "
                        f"W={w_stat:.1f}, Z={z_val:.2f}, "
                        f"p={_fmt_p(p_raw)}, r={r_eff:.3f}, "
                        f"n={n_w} ({tag}, "
                        f"Bonf. alpha={alpha_bonf:.4f})"
                    )
                    results.append((
                        "cs", sm,
                        f"{ref_cs} vs {cs}",
                        mt, p_raw, n_w, sig,
                        {"W": w_stat, "Z": z_val,
                         "r": r_eff,
                         "mdn_ref": mdn_a,
                         "mdn_comp": mdn_b,
                         "alpha_bonf": alpha_bonf},
                    ))
                except Exception as e:
                    lines.append(
                        f"    vs {cs} [{mt}]: {e}"
                    )

    # --- 2. Matching method comparison ---
    lines.append("\n" + "=" * 70)
    lines.append(
        f"MATCHING METHOD COMPARISON (ref={ref_sm}, "
        f"Friedman + Wilcoxon, alpha={alpha})"
    )
    lines.append("=" * 70)

    for cs in color_spaces:
        rk = (cs, ref_sm)
        if rk not in cs_sm_map:
            continue
        rn = cs_sm_map[rk]
        lines.append(f"\n  Color space: {cs}")

        # Gather all sub-methods that exist for this color space
        sms_with_cs = [
            sm for sm in sub_methods if (cs, sm) in cs_sm_map
        ]

        # Only test the primary metric to keep reporting concise
        mt = primary_metric
        if True:
            k_groups = len(sms_with_cs)
            n_post_hoc = k_groups - 1
            alpha_bonf = (
                alpha / n_post_hoc if n_post_hoc > 0 else alpha
            )

            # --- Friedman omnibus across matching methods ---
            if k_groups >= 3:
                friedman_ds = ds_set.copy()
                for sm in sms_with_cs:
                    mn = cs_sm_map[(cs, sm)]
                    d = per_ds.get(mn, {}).get(mt, {})
                    friedman_ds &= set(d.keys())
                friedman_ds = sorted(friedman_ds)

                if len(friedman_ds) >= 5:
                    arrs = []
                    for sm in sms_with_cs:
                        mn = cs_sm_map[(cs, sm)]
                        d = per_ds[mn][mt]
                        arrs.append(
                            np.array([d[dd] for dd in friedman_ds])
                        )
                    stacked = np.column_stack(arrs)
                    ok = ~np.isnan(stacked).any(axis=1)
                    n_obs = int(ok.sum())
                    if n_obs >= 5:
                        clean = stacked[ok]
                        try:
                            f_stat, f_p = friedmanchisquare(
                                *[clean[:, i]
                                  for i in range(clean.shape[1])]
                            )
                            df = k_groups - 1
                            w_k = _kendall_w(f_stat, n_obs, k_groups)
                            f_sig = f_p < alpha
                            f_tag = "*" if f_sig else "n.s."
                            sm_list = ", ".join(sms_with_cs)
                            lines.append(
                                f"    Friedman [{mt}] ({sm_list}): "
                                f"X2({df})={f_stat:.2f}, "
                                f"p={_fmt_p(f_p)}, "
                                f"W={w_k:.3f}, "
                                f"n={n_obs} ({f_tag})"
                            )
                            lines.append(
                                f"      Bonferroni-corrected alpha "
                                f"for {n_post_hoc} post-hoc "
                                f"comparisons: {alpha_bonf:.4f}"
                            )
                            results.append((
                                "mm_friedman", cs,
                                f"Friedman({sm_list})",
                                mt, f_p, n_obs, f_sig,
                                {"chi2": f_stat, "df": df,
                                 "W": w_k},
                            ))
                        except Exception as e:
                            lines.append(
                                f"    Friedman [{mt}]: {e}"
                            )
                    else:
                        lines.append(
                            f"    Friedman [{mt}]: "
                            f"<5 clean obs (skip)"
                        )

            # --- Post-hoc Wilcoxon: ref vs each other method ---
            for sm in sub_methods:
                if sm == ref_sm:
                    continue
                ck = (cs, sm)
                if ck not in cs_sm_map:
                    continue
                cn = cs_sm_map[ck]
                a, b, n = _paired(rn, cn, mt)
                if n < 5:
                    lines.append(
                        f"    vs {sm} [{mt}]: n={n} (skip)"
                    )
                    continue
                if np.allclose(a, b):
                    lines.append(
                        f"    vs {sm} [{mt}]: identical"
                    )
                    continue
                try:
                    w_stat, z_val, p_raw, r_eff, n_w = (
                        _wilcoxon_effect_size(a, b)
                    )
                    mdn_a = float(np.median(a))
                    mdn_b = float(np.median(b))
                    sig = p_raw < alpha_bonf
                    tag = "*" if sig else "n.s."
                    lines.append(
                        f"    vs {sm} [{mt}]: "
                        f"Mdn_ref={mdn_a:.4f}, "
                        f"Mdn_{sm}={mdn_b:.4f}, "
                        f"W={w_stat:.1f}, Z={z_val:.2f}, "
                        f"p={_fmt_p(p_raw)}, r={r_eff:.3f}, "
                        f"n={n_w} ({tag}, "
                        f"Bonf. alpha={alpha_bonf:.4f})"
                    )
                    results.append((
                        "mm", cs,
                        f"{ref_sm} vs {sm}",
                        mt, p_raw, n_w, sig,
                        {"W": w_stat, "Z": z_val,
                         "r": r_eff,
                         "mdn_ref": mdn_a,
                         "mdn_comp": mdn_b,
                         "alpha_bonf": alpha_bonf},
                    ))
                except Exception as e:
                    lines.append(
                        f"    vs {sm} [{mt}]: {e}"
                    )

    # --- Build caption (primary_metric only) ---
    pm_display = METRIC_CONFIG.get(
        primary_metric, {"name": primary_metric}
    )["name"]
    # Strip LaTeX arrow annotation for cleaner caption text
    pm_clean = re.sub(
        r"\s*\$\\(up|down)arrow\$", "", pm_display,
    )

    caption_parts: List[str] = []

    # Color space Friedman results on primary metric
    cs_friedman = [
        r for r in results
        if r[0] == "cs_friedman" and r[3] == primary_metric
    ]
    if cs_friedman:
        for _, sm, comp, _, p, n, sig, extra in cs_friedman:
            tag = "sig." if sig else "n.s."
            chi2 = extra["chi2"]
            df = extra["df"]
            w_k = extra["W"]
            caption_parts.append(
                f"Friedman color spaces ({sm}): "
                f"$\\chi^2({df})={chi2:.2f}$, "
                f"{_fmt_p_latex(p)}, "
                f"Kendall's $W={w_k:.3f}$ ({tag}, $n={n}$)"
            )

    # Color space pairwise results on primary metric
    cs_pm = [
        r for r in results
        if r[0] == "cs" and r[3] == primary_metric
    ]
    if cs_pm:
        by_sm: Dict[str, list] = {}
        for _, sm, comp, _, p, _, sig, extra in cs_pm:
            by_sm.setdefault(sm, []).append(
                (comp, p, sig, extra)
            )
        for sm, comps in sorted(by_sm.items()):
            alpha_b = comps[0][3]["alpha_bonf"]
            strs = [
                f"{c} ({_fmt_p_latex(p)}, "
                f"$Z={ex['Z']:.2f}$, "
                f"$r={ex['r']:.2f}$, "
                f"{'sig.' if s else 'n.s.'})"
                for c, p, s, ex in comps
            ]
            any_sig = any(s for _, _, s, _ in comps)
            prefix = f"Wilcoxon color spaces ({sm})"
            bonf_note = (
                f"Bonferroni $\\alpha={alpha_b:.4f}$"
            )
            if not any_sig:
                caption_parts.append(
                    f"{prefix} [{bonf_note}]: "
                    f"no significant differences -- "
                    + ", ".join(strs)
                )
            else:
                caption_parts.append(
                    f"{prefix} [{bonf_note}]: "
                    + ", ".join(strs)
                )

    # Matching method Friedman results on primary metric
    mm_friedman = [
        r for r in results
        if r[0] == "mm_friedman" and r[3] == primary_metric
    ]
    if mm_friedman:
        for _, cs, comp, _, p, n, sig, extra in mm_friedman:
            tag = "sig." if sig else "n.s."
            chi2 = extra["chi2"]
            df = extra["df"]
            w_k = extra["W"]
            caption_parts.append(
                f"Friedman matching methods ({cs}): "
                f"$\\chi^2({df})={chi2:.2f}$, "
                f"{_fmt_p_latex(p)}, "
                f"Kendall's $W={w_k:.3f}$ ({tag}, $n={n}$)"
            )

    # Matching method pairwise results on primary metric
    mm_pm = [
        r for r in results
        if r[0] == "mm" and r[3] == primary_metric
    ]
    if mm_pm:
        by_cs: Dict[str, list] = {}
        for _, cs, comp, _, p, _, sig, extra in mm_pm:
            by_cs.setdefault(cs, []).append(
                (comp, p, sig, extra)
            )
        for cs, comps in sorted(by_cs.items()):
            alpha_b = comps[0][3]["alpha_bonf"]
            strs = [
                f"{c} ({_fmt_p_latex(p)}, "
                f"$Z={ex['Z']:.2f}$, "
                f"$r={ex['r']:.2f}$, "
                f"{'sig.' if s else 'n.s.'})"
                for c, p, s, ex in comps
            ]
            bonf_note = (
                f"Bonferroni $\\alpha={alpha_b:.4f}$"
            )
            caption_parts.append(
                f"Wilcoxon matching methods ({cs}) "
                f"[{bonf_note}]: "
                + ", ".join(strs)
            )

    if caption_parts:
        caption_suffix = (
            f" Friedman test (omnibus) + Wilcoxon signed-rank "
            f"post-hoc tests with Bonferroni correction "
            f"($\\alpha={alpha}$) on {pm_clean}: "
            + ". ".join(caption_parts) + "."
        )
    else:
        caption_suffix = ""

    return "\n".join(lines), caption_suffix


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from color "
                                     "space evaluation results.")
    parser.add_argument("--results_dir", type=str,
                        default="/data/local/colorist/results/color_space_evaluation",
                        help="Root directory containing result subdirectories.")
    parser.add_argument("--output_dir", type=str,
                        default="/data/local/colorist/results/color_space_evaluation/tables",
                        help="Directory to save LaTeX tables.")
    parser.add_argument("--split", type=str, default="test-test",
                        help="Dataset split to evaluate (e.g., test-test, val-val).")
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS,
                        help="List of metrics to include in the table.")

    args = parser.parse_args()

    results_path = Path(args.results_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Global accumulator for average across ALL datasets (MedMNIST + Other)
    # Structure: {method: {metric: [per-dataset mean values]}}
    all_datasets_data: Dict[str, Dict[str, List[float]]] = {}
    all_datasets_std: Dict[str, Dict[str, List[float]]] = {}
    all_dataset_count = 0

    # For statistical tests: {method: {metric: {dataset: mean}}}
    per_dataset_means: Dict[
        str, Dict[str, Dict[str, float]]
    ] = {}
    all_processed_datasets: List[str] = []

    # 1. Process MedMNIST Average
    print("Processing MedMNIST datasets for average table...")
    # Aggregation: method_name -> metric -> list of means across datasets
    medmnist_aggregation = {}
    medmnist_colored_aggregation = {}  # For colored datasets only
    medmnist_grayscale_aggregation = {}  # For grayscale datasets only

    for dataset in MEDMNIST_DATASETS:
        dataset_metrics = load_metrics(results_path, dataset, args.split)

        if dataset_metrics:
            # Process the nested structure
            individual_data = process_dataset_metrics(dataset_metrics, args.metrics)

            # Add to aggregation
            for method_name, metrics_dict in individual_data.items():
                if method_name not in medmnist_aggregation:
                    medmnist_aggregation[method_name] = {}
                
                for metric_name, (mean, std) in metrics_dict.items():
                    if metric_name not in medmnist_aggregation[method_name]:
                        medmnist_aggregation[method_name][metric_name] = []
                    medmnist_aggregation[method_name][metric_name].append(mean)

                    # Add to colored aggregation if applicable
                    if dataset in MEDMNIST_COLORED:
                        if method_name not in medmnist_colored_aggregation:
                            medmnist_colored_aggregation[method_name] = {}
                        if metric_name not in medmnist_colored_aggregation[method_name]:
                            medmnist_colored_aggregation[method_name][metric_name] = []
                        medmnist_colored_aggregation[method_name][metric_name].append(mean)

                    # Add to grayscale aggregation if applicable
                    if dataset in MEDMNIST_GRAYSCALE:
                        if method_name not in medmnist_grayscale_aggregation:
                            medmnist_grayscale_aggregation[method_name] = {}
                        if metric_name not in medmnist_grayscale_aggregation[method_name]:
                            medmnist_grayscale_aggregation[method_name][metric_name] = []
                        medmnist_grayscale_aggregation[method_name][metric_name].append(mean)

                    # Add to global (all datasets) aggregation
                    if method_name not in all_datasets_data:
                        all_datasets_data[method_name] = {}
                        all_datasets_std[method_name] = {}
                    if metric_name not in all_datasets_data[method_name]:
                        all_datasets_data[method_name][metric_name] = []
                        all_datasets_std[method_name][metric_name] = []
                    if not np.isnan(mean):
                        all_datasets_data[method_name][metric_name].append(mean)
                        all_datasets_std[method_name][metric_name].append(std)

                    # Per-dataset tracking for statistical tests
                    per_dataset_means.setdefault(
                        method_name, {},
                    ).setdefault(
                        metric_name, {},
                    )[dataset] = mean

            all_dataset_count += 1
            all_processed_datasets.append(dataset)

            # Save individual table
            caption = f"Color space evaluation on {dataset} ({args.split}). Mean $\\pm$ Standard Deviation."
            label = f"tab:colorspace_{dataset}_{args.split}"
            latex_content = generate_latex_table(individual_data, args.metrics,
                                                 caption, label)

            out_file = output_path / f"colorspace_{dataset}_{args.split}.tex"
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
        # Run statistical tests
        report, caption_suffix = run_statistical_tests(
            per_dataset_means, args.metrics,
            MEDMNIST_DATASETS,
        )
        print(report)

        # Save detailed test report
        report_file = (
            output_path
            / f"colorspace_medmnist_average_{args.split}_stats.txt"
        )
        with open(report_file, 'w') as f:
            f.write(report)
        print(f"Saved statistical test report to {report_file}")

        caption = (
            f"Average color space evaluation across all MedMNIST "
            f"datasets ({args.split}). "
            f"Mean $\\pm$ Standard Deviation of dataset means."
            + caption_suffix
        )
        label = f"tab:colorspace_medmnist_avg_{args.split}"
        latex_content = generate_latex_table(
            avg_medmnist_data, args.metrics, caption, label,
        )

        out_file = output_path / f"colorspace_medmnist_average_{args.split}.tex"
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
        # Run statistical tests (colored subset)
        report_c, caption_suffix_c = run_statistical_tests(
            per_dataset_means, args.metrics,
            MEDMNIST_COLORED,
        )
        print(report_c)

        report_file_c = (
            output_path
            / f"colorspace_medmnist_colored_average_{args.split}_stats.txt"
        )
        with open(report_file_c, 'w') as f:
            f.write(report_c)

        caption = (
            f"Average color space evaluation across colored "
            f"MedMNIST datasets ({args.split}). "
            f"Mean $\\pm$ Standard Deviation of dataset means."
            + caption_suffix_c
        )
        label = f"tab:colorspace_medmnist_colored_avg_{args.split}"
        latex_content = generate_latex_table(
            avg_colored_data, args.metrics, caption, label,
        )

        out_file = output_path / f"colorspace_medmnist_colored_average_{args.split}.tex"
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
        # Run statistical tests (grayscale subset)
        report_g, caption_suffix_g = run_statistical_tests(
            per_dataset_means, args.metrics,
            MEDMNIST_GRAYSCALE,
        )
        print(report_g)

        report_file_g = (
            output_path
            / f"colorspace_medmnist_grayscale_average_{args.split}_stats.txt"
        )
        with open(report_file_g, 'w') as f:
            f.write(report_g)

        caption = (
            f"Average color space evaluation across grayscale "
            f"MedMNIST datasets ({args.split}). "
            f"Mean $\\pm$ Standard Deviation of dataset means."
            + caption_suffix_g
        )
        label = (
            f"tab:colorspace_medmnist_grayscale_avg_{args.split}"
        )
        latex_content = generate_latex_table(
            avg_grayscale_data, args.metrics, caption, label,
        )

        out_file = output_path / f"colorspace_medmnist_grayscale_average_{args.split}.tex"
        with open(out_file, 'w') as f:
            f.write(latex_content)
        print(f"Saved grayscale MedMNIST average table to {out_file}")
    else:
        print("No grayscale MedMNIST data found to aggregate.")

    # 3. Process any other datasets found in the directory (Non-MedMNIST)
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
            if dataset_name in MEDMNIST_DATASETS:
                continue

            print(f"Processing {dataset_name}...")
            dataset_metrics = load_metrics(results_path, dataset_name, args.split)

            if dataset_metrics:
                individual_data = process_dataset_metrics(dataset_metrics, args.metrics)

                # Accumulate into global (all datasets) aggregation
                for method_name, m_data in individual_data.items():
                    if method_name not in all_datasets_data:
                        all_datasets_data[method_name] = {}
                        all_datasets_std[method_name] = {}
                    for metric_name, (mean_val, std_val) in m_data.items():
                        if metric_name not in all_datasets_data[method_name]:
                            all_datasets_data[method_name][metric_name] = []
                            all_datasets_std[method_name][metric_name] = []
                        if not np.isnan(mean_val):
                            all_datasets_data[method_name][metric_name].append(mean_val)
                            all_datasets_std[method_name][metric_name].append(std_val)

                        # Per-dataset tracking for statistical tests
                        per_dataset_means.setdefault(
                            method_name, {},
                        ).setdefault(
                            metric_name, {},
                        )[dataset_name] = mean_val

                all_dataset_count += 1
                all_processed_datasets.append(dataset_name)

                caption = f"Color space evaluation on {dataset_name} ({args.split}). Mean $\\pm$ Standard Deviation."
                label = f"tab:colorspace_{dataset_name}_{args.split}"
                latex_content = generate_latex_table(individual_data, args.metrics,
                                                     caption, label)

                out_file = output_path / f"colorspace_{dataset_name}_{args.split}.tex"
                with open(out_file, 'w') as f:
                    f.write(latex_content)
                print(f"Saved table for {dataset_name} to {out_file}")

    # =================================================================
    # 4. Average table across ALL datasets (MedMNIST + Other)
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

        caption = (
            f"Average color space evaluation across "
            f"{all_dataset_count} datasets "
            f"({args.split}). Mean $\\pm$ Standard Deviation."
        )

        # Run statistical tests across all datasets
        if all_processed_datasets:
            report_all, caption_suffix_all = run_statistical_tests(
                per_dataset_means, args.metrics,
                all_processed_datasets,
            )
            print(report_all)

            report_file_all = (
                output_path
                / f"colorspace_average_{args.split}_stats.txt"
            )
            with open(report_file_all, 'w') as f:
                f.write(report_all)
            print(
                f"Saved statistical test report to "
                f"{report_file_all}"
            )
            caption += caption_suffix_all

        label = f"tab:colorspace_average_{args.split}"
        latex_content = generate_latex_table(avg_all_data, args.metrics, caption, label)

        out_file = output_path / f"colorspace_average_{args.split}.tex"
        with open(out_file, 'w') as f:
            f.write(latex_content)
        print(f"Saved average table to {out_file}")
    else:
        print("No datasets found \u2013 skipping overall average table generation.")


if __name__ == "__main__":
    main()
