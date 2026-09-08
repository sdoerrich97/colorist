"""
xAILab Bamberg
University of Bamberg

@description:
Generate LaTeX tables from color space evaluation experiment metrics JSON files.
Creates separate tables for content and color metrics for each dataset split pair.
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import spearmanr, kendalltau
from collections import defaultdict


def format_mean_std(values: List[float], precision: int = 3) -> str:
    """
    Format mean ± std for LaTeX table.
    
    Args:
        values: List of metric values across seeds
        precision: Number of decimal places
        
    Returns:
        Formatted string "mean ± std"
    """
    if not values or all(v is None for v in values):
        return "-"
    
    valid_values = [v for v in values if v is not None]
    if not valid_values:
        return "-"
    
    mean = np.mean(valid_values)
    std = np.std(valid_values)
    
    # Format with specified precision
    return f"${mean:.{precision}f} \\pm {std:.{precision}f}$"


def get_channel_label(channels_str: str) -> str:
    """
    Convert channel string to readable label.
    
    Args:
        channels_str: Channel string like "[0, 1, 2]" or "[0]"
        
    Returns:
        Readable label like "C: 0, 1, 2" or "C: 0"
    """
    # Remove brackets and spaces
    channels = channels_str.strip("[]").replace(" ", "")
    return f"C: {channels}"


def get_method_label(method: str) -> str:
    """
    Convert method name to readable label.
    
    Args:
        method: Method name like "mean_std" or "histogram"
        
    Returns:
        Readable label
    """
    if method == "mean_std":
        return "Mean-Std"
    elif method == "histogram":
        return "Histogram"
    return method.title()


def get_color_space_label(color_space: str) -> str:
    """
    Convert color space name to readable label.
    
    Args:
        color_space: Color space name like "rgb", "lab", etc.
        
    Returns:
        Readable label
    """
    return color_space.upper()


def generate_content_metrics_table(split_key: str, split_data: Dict, 
                                   edge_methods: List[str], 
                                   depth_methods: List[str],
                                   caption: str = "") -> str:
    """
    Generate LaTeX table for content metrics.
    
    Args:
        split_key: Split pair key (e.g., "train-val")
        split_data: Metrics data for this split
        edge_methods: List of edge detection methods (typically just ["ldc"])
        depth_methods: List of depth estimation methods (typically just ["depthanything_v2_large"])
        caption: Table caption
        
    Returns:
        LaTeX table code
    """
    # Define content metrics
    basic_content_metrics = [
        ("luminance_ssim", "SSIM"),
        ("lpips", "LPIPS")
    ]
    
    edge_metric_types = [
        ("similarity", "Similarity"),
        ("dists", "DISTS"),
        ("adists", "A-DISTS")
    ]
    
    depth_metric_types = [
        ("consistency", "Consistency"),
        ("dists", "DISTS"),
        ("adists", "A-DISTS")
    ]
    
    # Method labels for headers (only used if multiple methods exist)
    edge_labels = {
        "hed": "HED",
        "ldc": "LDC",
        "sobel": "Sobel"
    }
    
    depth_labels = {
        "depthpro": "DepthPro",
        "depthanything_v2_large": "Depth Anything V2",
        "dpt_large": "DPT-Large"
    }
    
    # Calculate total columns
    num_basic = len(basic_content_metrics)
    num_edge = len(edge_metric_types)  # Only one edge method now
    num_depth = len(depth_metric_types)  # Only one depth method now
    total_cols = num_basic + num_edge + num_depth
    
    # Start building table
    lines = []
    lines.append("\\begin{table}[htb]")
    lines.append(f"    \\caption{{{caption}}}")
    lines.append("    \\centering")
    lines.append("    \\small")  # Make table smaller to fit
    
    # Column specification
    col_spec = "l" + "r" * total_cols
    lines.append(f"    \\begin{{tabular}}{{{col_spec}}}")
    lines.append("        \\toprule")
    
    # Header row 1: Main grouping
    header1 = "        \\multirow{2}{*}{Configuration}"
    header1 += f" & \\multicolumn{{{num_basic}}}{{c}}{{Basic}}"
    header1 += f" & \\multicolumn{{{num_edge}}}{{c}}{{Edge (LDC)}}"
    header1 += f" & \\multicolumn{{{num_depth}}}{{c}}{{Depth (DA-V2)}}"
    header1 += " \\\\"
    lines.append(header1)
    
    # Header row 2: Specific metrics
    header2 = "        "
    # Basic metrics
    for _, label in basic_content_metrics:
        header2 += f" & {label}"
    
    # Edge metric types
    for _, label in edge_metric_types:
        header2 += f" & {label}"
    
    # Depth metric types
    for _, label in depth_metric_types:
        header2 += f" & {label}"
    
    header2 += " \\\\"
    lines.append(header2)
    lines.append("        \\midrule")
    
    # Data rows - organized by color space, method, channels
    first_color_space = True
    for color_space in sorted(split_data.keys()):
        if not first_color_space:
            lines.append("        \\midrule")
        first_color_space = False
        
        # Color space header
        lines.append(f"        \\multicolumn{{{total_cols + 1}}}{{l}}{{\\textit{{{get_color_space_label(color_space)}}}}} \\\\")
        
        for method in sorted(split_data[color_space].keys()):
            # Method subheader
            lines.append(f"        \\quad \\multicolumn{{{total_cols + 1}}}{{l}}{{{get_method_label(method)}}} \\\\")
            
            # Channel configurations
            for channels_str in sorted(split_data[color_space][method].keys()):
                metrics_data = split_data[color_space][method][channels_str]
                
                row = f"        \\quad\\quad {get_channel_label(channels_str)}"
                
                # Basic content metrics
                for metric_key, _ in basic_content_metrics:
                    values = metrics_data.get(metric_key, [])
                    row += f" & {format_mean_std(values)}"
                
                # Edge metrics (single method: ldc)
                edge_method = edge_methods[0] if edge_methods else "ldc"
                for metric_type, _ in edge_metric_types:
                    metric_key = f"edge_{metric_type}_{edge_method}"
                    values = metrics_data.get(metric_key, [])
                    row += f" & {format_mean_std(values)}"
                
                # Depth metrics (single method: depthanything_v2_large)
                depth_method = depth_methods[0] if depth_methods else "depthanything_v2_large"
                for metric_type, _ in depth_metric_types:
                    metric_key = f"depth_{metric_type}_{depth_method}"
                    values = metrics_data.get(metric_key, [])
                    row += f" & {format_mean_std(values)}"
                
                row += " \\\\"
                lines.append(row)
    
    lines.append("        \\bottomrule")
    lines.append("    \\end{tabular}")
    lines.append("    \\label{tab:content_" + split_key.replace("-", "_") + "}")
    lines.append("\\end{table}")
    
    return "\n".join(lines)


def generate_color_metrics_table(split_key: str, split_data: Dict, caption: str = "") -> str:
    """
    Generate LaTeX table for color/style metrics.
    
    Args:
        split_key: Split pair key (e.g., "train-val")
        split_data: Metrics data for this split
        caption: Table caption
        
    Returns:
        LaTeX table code
    """
    # Define color/style metrics
    color_metrics = [
        ("wasserstein_distance", "Wasserstein"),
        ("kl_divergence", "KL Div."),
        ("js_divergence", "JS Div."),
        ("chi_square", "Chi-Sq."),
        ("histogram_intersection", "Hist. Int."),
        ("color_moment_distance", "Color Moment"),
        ("fid", "FID"),
        ("gatys_style_loss", "Gatys Style"),
    ]
    
    num_cols = len(color_metrics)
    
    # Start building table
    lines = []
    lines.append("\\begin{table}[htb]")
    lines.append(f"    \\caption{{{caption}}}")
    lines.append("    \\centering")
    lines.append("    \\small")
    
    # Column specification
    col_spec = "l" + "r" * num_cols
    lines.append(f"    \\begin{{tabular}}{{{col_spec}}}")
    lines.append("        \\toprule")
    
    # Header row
    header = "        Configuration"
    for _, label in color_metrics:
        header += f" & {label}"
    header += " \\\\"
    lines.append(header)
    lines.append("        \\midrule")
    
    # Data rows - organized by color space, method, channels
    first_color_space = True
    for color_space in sorted(split_data.keys()):
        if not first_color_space:
            lines.append("        \\midrule")
        first_color_space = False
        
        # Color space header
        lines.append(f"        \\multicolumn{{{num_cols + 1}}}{{l}}{{\\textit{{{get_color_space_label(color_space)}}}}} \\\\")
        
        for method in sorted(split_data[color_space].keys()):
            # Method subheader
            lines.append(f"        \\quad \\multicolumn{{{num_cols + 1}}}{{l}}{{{get_method_label(method)}}} \\\\")
            
            # Channel configurations
            for channels_str in sorted(split_data[color_space][method].keys()):
                metrics_data = split_data[color_space][method][channels_str]
                
                row = f"        \\quad\\quad {get_channel_label(channels_str)}"
                
                # Add all color metrics
                for metric_key, _ in color_metrics:
                    values = metrics_data.get(metric_key, [])
                    row += f" & {format_mean_std(values)}"
                
                row += " \\\\"
                lines.append(row)
    
    lines.append("        \\bottomrule")
    lines.append("    \\end{tabular}")
    lines.append("    \\label{tab:color_" + split_key.replace("-", "_") + "}")
    lines.append("\\end{table}")
    
    return "\n".join(lines)


def aggregate_metrics_across_splits(metrics: Dict) -> Dict[str, Dict[str, List[float]]]:
    """
    Aggregate metrics across all split pairs for each configuration.
    
    Args:
        metrics: Full metrics dictionary with all splits
        
    Returns:
        Dictionary mapping configuration key to metric values across splits
        Format: {config_key: {metric_name: [values_across_splits]}}
    """
    aggregated = defaultdict(lambda: defaultdict(list))
    
    for split_key, split_data in metrics.items():
        for color_space, color_data in split_data.items():
            for method, method_data in color_data.items():
                for channels_str, metrics_data in method_data.items():
                    # Create configuration key
                    config_key = f"{color_space}_{method}_{channels_str}"
                    
                    # Aggregate each metric
                    for metric_name, values in metrics_data.items():
                        # Compute mean across seeds for this split
                        valid_values = [v for v in values if v is not None]
                        if valid_values:
                            mean_value = np.mean(valid_values)
                            aggregated[config_key][metric_name].append(mean_value)
    
    return dict(aggregated)


def rank_configurations(aggregated_metrics: Dict, metric_name: str, lower_is_better: bool = True) -> List[Tuple[str, float, int]]:
    """
    Rank configurations by a specific metric.
    
    Args:
        aggregated_metrics: Aggregated metrics from aggregate_metrics_across_splits
        metric_name: Name of metric to rank by
        lower_is_better: Whether lower values are better (True for distances, False for similarities)
        
    Returns:
        List of (config_key, mean_value, rank) sorted by rank
    """
    # Compute mean across splits for each configuration
    config_means = []
    for config_key, metrics_data in aggregated_metrics.items():
        if metric_name in metrics_data and metrics_data[metric_name]:
            mean_value = np.mean(metrics_data[metric_name])
            config_means.append((config_key, mean_value))
    
    # Sort by metric value
    config_means.sort(key=lambda x: x[1], reverse=not lower_is_better)
    
    # Assign ranks
    ranked = [(config, value, rank + 1) for rank, (config, value) in enumerate(config_means)]
    
    return ranked


def generate_ranking_table(aggregated_metrics: Dict, dataset_name: str, caption: str = "") -> str:
    """
    Generate LaTeX table ranking configurations across all metrics.
    
    Args:
        aggregated_metrics: Aggregated metrics from aggregate_metrics_across_splits
        dataset_name: Name of dataset for labeling
        caption: Table caption
        
    Returns:
        LaTeX table code
    """
    # Define metrics and whether lower is better
    metrics_config = [
        # Content metrics (lower is better for distances, higher for similarities)
        ("luminance_ssim", "SSIM", False),
        ("lpips", "LPIPS", True),
        ("edge_similarity_ldc", "Edge Sim.", False),
        ("edge_dists_ldc", "Edge DISTS", True),
        ("edge_adists_ldc", "Edge A-DISTS", True),
        ("depth_consistency_depthanything_v2_large", "Depth Cons.", False),
        ("depth_dists_depthanything_v2_large", "Depth DISTS", True),
        ("depth_adists_depthanything_v2_large", "Depth A-DISTS", True),
        # Color metrics (lower is better for distances)
        ("wasserstein_distance", "Wasserstein", True),
        ("kl_divergence", "KL Div.", True),
        ("color_moment_distance", "Color Moment", True),
        ("fid", "FID", True),
        ("gatys_style_loss", "Gatys Style", True),
    ]
    
    # Compute rankings for each metric
    all_rankings = {}
    for metric_key, metric_label, lower_better in metrics_config:
        rankings = rank_configurations(aggregated_metrics, metric_key, lower_better)
        all_rankings[metric_key] = {config: rank for config, _, rank in rankings}
    
    # Compute average rank for each configuration
    config_avg_ranks = defaultdict(list)
    for metric_key in all_rankings.keys():
        for config, rank in all_rankings[metric_key].items():
            config_avg_ranks[config].append(rank)
    
    # Calculate mean rank
    config_mean_ranks = {
        config: np.mean(ranks) 
        for config, ranks in config_avg_ranks.items()
    }
    
    # Sort configurations by mean rank
    sorted_configs = sorted(config_mean_ranks.items(), key=lambda x: x[1])
    
    # Start building table
    lines = []
    lines.append("\\begin{table}[htb]")
    lines.append(f"    \\caption{{{caption}}}")
    lines.append("    \\centering")
    lines.append("    \\scriptsize")  # Very small font for many columns
    
    # Column specification
    num_metrics = len(metrics_config)
    col_spec = "l" + "c" * num_metrics + "c"  # Last column for mean rank
    lines.append(f"    \\begin{{tabular}}{{{col_spec}}}")
    lines.append("        \\toprule")
    
    # Header
    header = "        Configuration"
    for _, label, _ in metrics_config:
        header += f" & {label}"
    header += " & Mean Rank \\\\"
    lines.append(header)
    lines.append("        \\midrule")
    
    # Data rows - show top 20 configurations
    for config_key, mean_rank in sorted_configs[:20]:
        # Parse configuration
        parts = config_key.rsplit('_', 1)  # Split from right to preserve color space names with underscores
        if len(parts) == 2:
            color_method, channels_str = parts
            # Further split color_space and method
            color_parts = color_method.rsplit('_', 1)
            if len(color_parts) == 2:
                color_space, method = color_parts
            else:
                color_space = color_method
                method = ""
        else:
            color_space = config_key
            method = ""
            channels_str = ""
        
        # Format configuration name
        config_name = f"{get_color_space_label(color_space)}-{get_method_label(method)}-{get_channel_label(channels_str)}"
        
        row = f"        {config_name}"
        
        # Add rank for each metric
        for metric_key, _, _ in metrics_config:
            if metric_key in all_rankings and config_key in all_rankings[metric_key]:
                rank = all_rankings[metric_key][config_key]
                row += f" & {rank}"
            else:
                row += " & -"
        
        # Add mean rank
        row += f" & {mean_rank:.1f} \\\\"
        lines.append(row)
    
    lines.append("        \\bottomrule")
    lines.append("    \\end{tabular}")
    lines.append("    \\label{tab:ranking_" + dataset_name.replace("-", "_") + "}")
    lines.append("\\end{table}")
    
    return "\n".join(lines)


def compute_metric_correlations(aggregated_metrics: Dict) -> Tuple[Dict, Dict]:
    """
    Compute correlations between different metrics.
    
    Args:
        aggregated_metrics: Aggregated metrics from aggregate_metrics_across_splits
        
    Returns:
        Tuple of (correlation_matrix, p_values_matrix) as dictionaries
    """
    # Get all metric names
    all_metric_names = set()
    for config_data in aggregated_metrics.values():
        all_metric_names.update(config_data.keys())
    
    metric_names = sorted(all_metric_names)
    
    # Build data matrix: rows = configurations, columns = metrics
    # For each configuration, use mean across splits
    data_matrix = []
    valid_configs = []
    
    for config_key, metrics_data in aggregated_metrics.items():
        config_values = []
        valid = True
        for metric_name in metric_names:
            if metric_name in metrics_data and metrics_data[metric_name]:
                mean_value = np.mean(metrics_data[metric_name])
                config_values.append(mean_value)
            else:
                valid = False
                break
        
        if valid:
            data_matrix.append(config_values)
            valid_configs.append(config_key)
    
    if len(data_matrix) < 2:
        return {}, {}
    
    data_matrix = np.array(data_matrix)
    
    # Compute Spearman correlation (rank-based, more robust)
    n_metrics = len(metric_names)
    correlations = {}
    p_values = {}
    
    for i, metric1 in enumerate(metric_names):
        correlations[metric1] = {}
        p_values[metric1] = {}
        for j, metric2 in enumerate(metric_names):
            if i == j:
                correlations[metric1][metric2] = 1.0
                p_values[metric1][metric2] = 0.0
            else:
                corr, p_val = spearmanr(data_matrix[:, i], data_matrix[:, j])
                correlations[metric1][metric2] = corr
                p_values[metric1][metric2] = p_val
    
    return correlations, p_values


def generate_correlation_table(correlations: Dict, p_values: Dict, 
                               dataset_name: str, metric_type: str = "all",
                               caption: str = "") -> str:
    """
    Generate LaTeX table showing correlations between metrics.
    
    Args:
        correlations: Correlation matrix as nested dict
        p_values: P-values matrix as nested dict
        dataset_name: Dataset name for labeling
        metric_type: Type of metrics ("content", "color", "all")
        caption: Table caption
        
    Returns:
        LaTeX table code
    """
    # Filter metrics based on type
    if metric_type == "content":
        relevant_metrics = [
            "luminance_ssim", "lpips",
            "edge_similarity_ldc", "edge_dists_ldc", "edge_adists_ldc",
            "depth_consistency_depthanything_v2_large", "depth_dists_depthanything_v2_large", "depth_adists_depthanything_v2_large"
        ]
    elif metric_type == "color":
        relevant_metrics = [
            "wasserstein_distance", "kl_divergence", "js_divergence",
            "chi_square", "histogram_intersection", "color_moment_distance",
            "fid", "gatys_style_loss"
        ]
    else:
        relevant_metrics = list(correlations.keys())
    
    # Filter to only include metrics that exist
    metric_names = [m for m in relevant_metrics if m in correlations]
    
    if len(metric_names) == 0:
        return "% No metrics found for correlation table\n"
    
    # Abbreviate metric names for table
    metric_abbrev = {
        "luminance_ssim": "SSIM",
        "lpips": "LPIPS",
        "edge_similarity_ldc": "EdgeSim",
        "edge_dists_ldc": "EdgeDISTS",
        "edge_adists_ldc": "EdgeADISTS",
        "depth_consistency_depthanything_v2_large": "DepthCons",
        "depth_dists_depthanything_v2_large": "DepthDISTS",
        "depth_adists_depthanything_v2_large": "DepthADISTS",
        "wasserstein_distance": "Wasser.",
        "kl_divergence": "KL",
        "js_divergence": "JS",
        "chi_square": "Chi-Sq",
        "histogram_intersection": "HistInt",
        "color_moment_distance": "ColorMom",
        "fid": "FID",
        "gatys_style_loss": "Gatys"
    }
    
    # Start building table
    lines = []
    lines.append("\\begin{table}[htb]")
    lines.append(f"    \\caption{{{caption}}}")
    lines.append("    \\centering")
    lines.append("    \\tiny")  # Very small font
    
    # Column specification
    num_metrics = len(metric_names)
    col_spec = "l" + "r" * num_metrics
    lines.append(f"    \\begin{{tabular}}{{{col_spec}}}")
    lines.append("        \\toprule")
    
    # Header
    header = "        Metric"
    for metric in metric_names:
        abbrev = metric_abbrev.get(metric, metric[:6])
        header += f" & {abbrev}"
    header += " \\\\"
    lines.append(header)
    lines.append("        \\midrule")
    
    # Data rows
    for metric1 in metric_names:
        abbrev1 = metric_abbrev.get(metric1, metric1[:6])
        row = f"        {abbrev1}"
        
        for metric2 in metric_names:
            if metric1 in correlations and metric2 in correlations[metric1]:
                corr = correlations[metric1][metric2]
                p_val = p_values[metric1][metric2]
                
                # Format correlation with significance marker
                if p_val < 0.001:
                    sig = "***"
                elif p_val < 0.01:
                    sig = "**"
                elif p_val < 0.05:
                    sig = "*"
                else:
                    sig = ""
                
                # Color code: strong positive (>0.7), strong negative (<-0.7)
                if abs(corr) > 0.7:
                    row += f" & \\textbf{{{corr:.2f}{sig}}}"
                else:
                    row += f" & {corr:.2f}{sig}"
            else:
                row += " & -"
        
        row += " \\\\"
        lines.append(row)
    
    lines.append("        \\bottomrule")
    lines.append("    \\end{tabular}")
    lines.append("    \\label{tab:correlation_" + metric_type + "_" + dataset_name.replace("-", "_") + "}")
    lines.append("    \\vspace{0.2cm}")
    lines.append("    \\footnotesize{***: p<0.001, **: p<0.01, *: p<0.05}")
    lines.append("\\end{table}")
    
    return "\n".join(lines)


def generate_tables_from_metrics(metrics_file: Path, output_dir: Path = None) -> None:
    """
    Generate LaTeX tables from metrics JSON file.
    
    Args:
        metrics_file: Path to metrics.json file
        output_dir: Directory to save tables (default: same as metrics_file)
    """
    if output_dir is None:
        output_dir = metrics_file.parent
    
    # Load metrics
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    
    config = data.get("experiment_config", {})
    metrics = data.get("metrics", {})
    
    # Get dataset info for captions
    dataset_source = config.get("dataset_source", "source")
    dataset_reference = config.get("dataset_reference", "reference")
    mode = config.get("mode", "")
    dataset_name = f"{dataset_source}-{dataset_reference}"
    
    # Get edge and depth methods (defaults to single methods)
    edge_methods = config.get("edge_methods", ["ldc"])
    depth_methods = config.get("depth_methods", ["depthanything_v2_large"])
    
    print(f"Processing metrics from: {metrics_file}")
    print(f"Dataset: {dataset_source} vs {dataset_reference} ({mode})")
    print(f"Found {len(metrics)} split pair(s)")
    
    # Generate tables for each split pair
    for split_key, split_data in metrics.items():
        print(f"\nGenerating tables for split pair: {split_key}")
        
        # Split key format: "source_split-reference_split"
        source_split, reference_split = split_key.split("-")
        
        # Generate content metrics table
        content_caption = f"Content metrics for {dataset_source} ({source_split}) $\\rightarrow$ {dataset_reference} ({reference_split})"
        content_table = generate_content_metrics_table(
            split_key, split_data, edge_methods, depth_methods, content_caption
        )
        
        # Save content table
        content_file = output_dir / f"table_content_{split_key}.tex"
        with open(content_file, 'w') as f:
            f.write(content_table)
        print(f"  Saved content table: {content_file}")
        
        # Generate color metrics table
        color_caption = f"Color and style metrics for {dataset_source} ({source_split}) $\\rightarrow$ {dataset_reference} ({reference_split})"
        color_table = generate_color_metrics_table(
            split_key, split_data, color_caption
        )
        
        # Save color table
        color_file = output_dir / f"table_color_{split_key}.tex"
        with open(color_file, 'w') as f:
            f.write(color_table)
        print(f"  Saved color table: {color_file}")
    
    # Generate ranking table across all splits
    print(f"\nGenerating ranking table across all splits...")
    aggregated_metrics = aggregate_metrics_across_splits(metrics)
    
    ranking_caption = f"Configuration rankings across all split pairs for {dataset_source} vs {dataset_reference}"
    ranking_table = generate_ranking_table(aggregated_metrics, dataset_name, ranking_caption)
    
    ranking_file = output_dir / f"table_ranking_{dataset_name}.tex"
    with open(ranking_file, 'w') as f:
        f.write(ranking_table)
    print(f"  Saved ranking table: {ranking_file}")
    
    # Generate correlation tables
    print(f"\nComputing metric correlations...")
    correlations, p_values = compute_metric_correlations(aggregated_metrics)
    
    if correlations:
        # All metrics correlation
        print(f"  Generating correlation table (all metrics)...")
        corr_caption_all = f"Metric correlations for {dataset_source} vs {dataset_reference} (all metrics)"
        corr_table_all = generate_correlation_table(
            correlations, p_values, dataset_name, "all", corr_caption_all
        )
        corr_file_all = output_dir / f"table_correlation_all_{dataset_name}.tex"
        with open(corr_file_all, 'w') as f:
            f.write(corr_table_all)
        print(f"  Saved correlation table (all): {corr_file_all}")
        
        # Content metrics correlation
        print(f"  Generating correlation table (content metrics)...")
        corr_caption_content = f"Content metric correlations for {dataset_source} vs {dataset_reference}"
        corr_table_content = generate_correlation_table(
            correlations, p_values, dataset_name, "content", corr_caption_content
        )
        corr_file_content = output_dir / f"table_correlation_content_{dataset_name}.tex"
        with open(corr_file_content, 'w') as f:
            f.write(corr_table_content)
        print(f"  Saved correlation table (content): {corr_file_content}")
        
        # Color metrics correlation
        print(f"  Generating correlation table (color metrics)...")
        corr_caption_color = f"Color metric correlations for {dataset_source} vs {dataset_reference}"
        corr_table_color = generate_correlation_table(
            correlations, p_values, dataset_name, "color", corr_caption_color
        )
        corr_file_color = output_dir / f"table_correlation_color_{dataset_name}.tex"
        with open(corr_file_color, 'w') as f:
            f.write(corr_table_color)
        print(f"  Saved correlation table (color): {corr_file_color}")
        
        # Generate correlation analysis summary
        print(f"\n=== Correlation Analysis Summary ===")
        print(f"Strong correlations (|r| > 0.7):")
        
        strong_corrs = []
        for m1 in correlations:
            for m2 in correlations[m1]:
                if m1 < m2:  # Avoid duplicates
                    corr = correlations[m1][m2]
                    p_val = p_values[m1][m2]
                    if abs(corr) > 0.7 and p_val < 0.05:
                        strong_corrs.append((m1, m2, corr, p_val))
        
        strong_corrs.sort(key=lambda x: abs(x[2]), reverse=True)
        for m1, m2, corr, p_val in strong_corrs[:10]:  # Top 10
            print(f"  {m1} <-> {m2}: r={corr:.3f} (p={p_val:.4f})")
    
    # Generate combined document with all tables
    combined_file = output_dir / "all_tables.tex"
    with open(combined_file, 'w') as f:
        f.write("% LaTeX tables generated from color transfer experiments\n")
        f.write("% Use \\input{filename.tex} to include individual tables in your document\n\n")
        f.write("% Required packages:\n")
        f.write("% \\usepackage{booktabs}\n")
        f.write("% \\usepackage{multirow}\n\n")
        
        f.write("% === Per-Split Tables ===\n")
        for split_key in sorted(metrics.keys()):
            f.write(f"% Split pair: {split_key}\n")
            f.write(f"% Content metrics: table_content_{split_key}.tex\n")
            f.write(f"% Color metrics: table_color_{split_key}.tex\n\n")
        
        f.write("% === Ranking Table (across all splits) ===\n")
        f.write(f"% Configuration rankings: table_ranking_{dataset_name}.tex\n\n")
        
        f.write("% === Correlation Tables ===\n")
        f.write(f"% All metrics: table_correlation_all_{dataset_name}.tex\n")
        f.write(f"% Content metrics: table_correlation_content_{dataset_name}.tex\n")
        f.write(f"% Color metrics: table_correlation_color_{dataset_name}.tex\n\n")
    
    print(f"\nAll tables generated successfully!")
    print(f"Output directory: {output_dir}")
    print(f"Combined reference: {combined_file}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Generate LaTeX tables from color transfer experiment metrics"
    )
    parser.add_argument(
        "metrics_file",
        type=str,
        help="Path to metrics.json file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for tables (default: same as metrics file)"
    )
    
    args = parser.parse_args()
    
    metrics_file = Path(args.metrics_file)
    if not metrics_file.exists():
        print(f"Error: Metrics file not found: {metrics_file}")
        return
    
    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir and not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
    
    generate_tables_from_metrics(metrics_file, output_dir)


if __name__ == "__main__":
    main()
