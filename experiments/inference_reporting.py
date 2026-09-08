"""
xAILab Bamberg
University of Bamberg

@description:
Inference speed and compute requirements evaluation script for colorist's
color transfer methods.

Follows best practices for accurate inference measurement:
- Warm-up phase (to stabilize timing)
- High-precision timing with proper synchronization
- Statistical reporting: mean, std, median, p95, p99 latencies
- Throughput measurement (samples/second)

Reference: "The Correct Way to Measure Inference Time of Deep Neural Networks"
https://medium.com/data-science/the-correct-way-to-measure-inference-time-of-deep-neural-networks-304a54e5187f
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from tqdm import tqdm

# For energy / CO2 tracking
try:
    from codecarbon import EmissionsTracker

    CODECARBON_AVAILABLE = True
except ImportError:
    CODECARBON_AVAILABLE = False
    print("Warning: codecarbon not available. Energy/CO2 will not be tracked.")

from experiments.color_transfer_factory import create_color_transfer_method
from experiments.data import create_dataset
from experiments.utils import ResizeWhileRetainAspectRatio, random_seed, worker_seed

# =============================================================================
# Configuration Constants
# =============================================================================
NUM_WARMUP_ITERATIONS = 50  # Warm-up iterations before timing
DEFAULT_NUM_ITERATIONS = 1000  # Number of timed iterations
DEFAULT_SEED = 265017005

# Available options for colorist methods
COLOR_SPACES = [
    "rgb",
    "lab",
    "hsv",
    "hsi",
    "hsd",
    "hed",
    "lch",
    "luv",
    "yuv",
    "ycbcr",
    "yiq",
    "ypbpr",
    "ydbdr",
]

COLOR_TRANSFER_METHODS = ["mean_std", "histogram", "ehm"]


WAVELET_TYPES = ["dwt", "swt"]

WAVELETS = ["haar", "db2", "db4", "sym2", "sym4", "coif1", "bior1.3"]

WAVELET_LEVELS = [1, 2, 3, 4]

K_METHODS = ["silhouette", "elbow", "variance", "dbscan", "gmm_bic", "entropy_gap"]

MATCHING_METHODS = [
    "hungarian",
    "greedy",
    "jonker_volgenant",
    "min_cost_max_flow",
    "gale_shapley",
    "sinkhorn",
]


def load_or_create_metrics_json(metrics_file: Path) -> dict:
    """Load existing metrics JSON or create new structure."""
    if metrics_file.exists():
        with open(metrics_file) as f:
            return json.load(f)
    return {"metrics": {}}


def compute_percentile(times: np.ndarray, percentile: float) -> float:
    """Compute percentile of timing measurements."""
    return float(np.percentile(times, percentile))


def create_method_key(config: dict[str, Any]) -> str:
    """
    Create a unique key for a method configuration.

    Args:
        config: Dictionary with method configuration

    Returns:
        String key for the configuration
    """
    color_space = config.get("color_space", "rgb")
    method = config.get("color_transfer_method", "mean_std")
    return f"{color_space}_{method}"


def measure_inference_speed(
    # Color space and method
    color_space: str,
    color_transfer_method: str,
    channels: list[int],
    # Data parameters
    data_path: str,
    dataset_name: str,
    output_path: str,
    input_size: int = 256,
    num_iterations: int = DEFAULT_NUM_ITERATIONS,
    seed: int = DEFAULT_SEED,
    num_workers: int = 4,
):
    """
    Measure inference speed of a colorist color transfer configuration.

    Follows best practices for accurate timing:
    1. Warm-up: Run NUM_WARMUP_ITERATIONS before timing
    2. High-precision timing: Use time.perf_counter()
    3. Statistical reporting: Mean, std, median, p95, p99 latencies
    4. Throughput: Samples processed per second

    Args:
        color_space: Color space name (e.g., 'lab', 'rgb', 'hsv')
        color_transfer_method: Transfer method ('mean_std', 'histogram', 'ehm')
        channels: Channels to apply transfer on
        data_path: Path to dataset
        dataset_name: Name of the dataset
        output_path: Directory for saving metrics
        input_size: Image size for processing
        num_iterations: Number of timed iterations
        seed: Random seed
        num_workers: Data loader workers
    """
    # Build configuration dict for method key
    config = {
        "color_space": color_space,
        "color_transfer_method": color_transfer_method,
    }
    method_key = create_method_key(config)

    # ==========================================================================
    # Setup
    # ==========================================================================
    print(f"\n{'=' * 70}")
    print(f"Inference Speed Evaluation: {method_key}")
    print(f"{'=' * 70}")

    print("\nConfiguration:")
    print(f"  Color Space: {color_space}")
    print(f"  Transfer Method: {color_transfer_method}")
    print(f"  Channels: {channels}")

    # Load the transfer function
    print(f"\nLoading {color_space} transfer function...")
    try:
        transfer_func = create_color_transfer_method(color_space=color_space)
    except Exception as e:
        print(f"Error loading transfer function: {e}")
        return

    # Setup output directory
    base_output_dir = Path(output_path) / "inference_speed_colorist" / dataset_name
    base_output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = base_output_dir / "metrics.json"

    metrics_data = load_or_create_metrics_json(metrics_file)

    # ==========================================================================
    # Prepare Data
    # ==========================================================================
    print(f"\nPreparing datasets (seed={seed})...")
    g = random_seed(seed)

    transform = v2.Compose(
        [
            ResizeWhileRetainAspectRatio(size=input_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )

    # Source dataset
    source_dataset = create_dataset(
        dataset_name=dataset_name,
        data_path=data_path,
        split="train",
        transform=transform,
        use_subset=True,
        subset_size=num_iterations + NUM_WARMUP_ITERATIONS,
        subset_seed=seed,
    )

    # Reference dataset (different seed)
    reference_dataset = create_dataset(
        dataset_name=dataset_name,
        data_path=data_path,
        split="train",
        transform=transform,
        use_subset=True,
        subset_size=num_iterations + NUM_WARMUP_ITERATIONS,
        subset_seed=seed + 1,
    )

    source_loader = DataLoader(
        source_dataset,
        batch_size=1,
        num_workers=num_workers,
        shuffle=False,
        worker_init_fn=worker_seed,
        generator=g,
        pin_memory=True,
    )

    reference_loader = DataLoader(
        reference_dataset,
        batch_size=1,
        num_workers=num_workers,
        shuffle=False,
        worker_init_fn=worker_seed,
        generator=g,
        pin_memory=True,
    )

    # Build transfer kwargs
    transfer_kwargs = {
        "method": color_transfer_method,
        "channels": channels,
    }

    # ==========================================================================
    # Warm-up Phase
    # ==========================================================================
    print(f"\nWarm-up ({NUM_WARMUP_ITERATIONS} iterations)...")

    warmup_iter = iter(zip(source_loader, reference_loader))
    for _ in tqdm(range(NUM_WARMUP_ITERATIONS), desc="Warm-up"):
        try:
            (source_img, _), (reference_img, _) = next(warmup_iter)
        except StopIteration:
            break

        # Convert to numpy for colorist functions
        # colorist expects [H, W, C] numpy arrays or torch tensors
        source_np = source_img.squeeze(0).permute(1, 2, 0).numpy()
        reference_np = reference_img.squeeze(0).permute(1, 2, 0).numpy()

        _ = transfer_func(source_np, reference_np, **transfer_kwargs)

    # ==========================================================================
    # Timed Inference Measurement
    # ==========================================================================
    print(f"\nMeasuring inference time ({num_iterations} iterations)...")

    timings = np.zeros(num_iterations)
    timed_iter = iter(zip(source_loader, reference_loader))

    # Initialise energy tracker (not started yet — avoids measuring data-loading overhead).
    # Energy is measured over the full timed loop and then divided by num_iterations to
    # obtain a per-sample estimate (necessary because power sensors poll at ~1 Hz).
    energy_tracker = None
    if CODECARBON_AVAILABLE:
        energy_tracker = EmissionsTracker(
            project_name=f"eval_{method_key}",
            measure_power_secs=1,
            save_to_file=False,
            log_level="error",
        )

    if energy_tracker is not None:
        energy_tracker.start()

    sustainability_metrics = None
    try:
        for i in tqdm(range(num_iterations), desc="Measuring"):
            try:
                (source_img, _), (reference_img, _) = next(timed_iter)
            except StopIteration:
                print(f"Warning: Dataset exhausted at iteration {i}")
                timings = timings[:i]
                break

            # Convert to numpy
            source_np = source_img.squeeze(0).permute(1, 2, 0).numpy()
            reference_np = reference_img.squeeze(0).permute(1, 2, 0).numpy()

            # Time the transfer
            start = time.perf_counter()
            _ = transfer_func(source_np, reference_np, **transfer_kwargs)
            end = time.perf_counter()

            timings[i] = end - start
    finally:
        # Stop energy tracker as soon as the timed loop exits (success or error)
        if energy_tracker is not None:
            try:
                total_emissions_kgco2 = energy_tracker.stop()
                emissions_data = energy_tracker.final_emissions_data
                total_energy_kwh = emissions_data.energy_consumed  # kWh for entire loop
                n_iters = len(timings) if len(timings) > 0 else num_iterations
                sustainability_metrics = {
                    "total_energy_kwh": total_energy_kwh,
                    "total_emissions_kgCO2eq": total_emissions_kgco2,
                    "per_sample_energy_Wh": (total_energy_kwh * 1000) / n_iters,
                    "per_sample_energy_mWh": (total_energy_kwh * 1e6) / n_iters,
                    "per_sample_emissions_mgCO2eq": (total_emissions_kgco2 * 1e6) / n_iters,
                    "num_iterations_measured": n_iters,
                    "country_iso_code": getattr(emissions_data, "country_iso_code", None),
                    "region": getattr(emissions_data, "region", None),
                    "measurement_note": (
                        "Energy measured over the full timed loop and divided by "
                        "num_iterations to amortise 1 Hz power-sensor polling. "
                        "CPU/DRAM energy via RAPL or TDP fallback (no GPU used). "
                        "Grid intensity: Germany (DEU) ~385 g CO2/kWh."
                    ),
                }
            except Exception as tracker_err:
                print(f"Warning: failed to stop energy tracker: {tracker_err}")

    # ==========================================================================
    # Compute Statistics
    # ==========================================================================
    print("\nComputing statistics...")

    # Core statistics
    mean_time = float(np.mean(timings))
    std_time = float(np.std(timings))
    median_time = float(np.median(timings))
    min_time = float(np.min(timings))
    max_time = float(np.max(timings))

    # Percentile latencies
    p50 = compute_percentile(timings, 50)
    p90 = compute_percentile(timings, 90)
    p95 = compute_percentile(timings, 95)
    p99 = compute_percentile(timings, 99)

    # Throughput
    throughput = 1.0 / mean_time if mean_time > 0 else 0.0

    # Total time
    total_time = float(np.sum(timings))

    # ==========================================================================
    # Report Results
    # ==========================================================================
    print(f"\n{'=' * 70}")
    print(f"Results: {method_key}")
    print(f"{'=' * 70}")
    print("\nLatency Statistics (seconds):")
    print(f"  Mean:   {mean_time:.6f} ± {std_time:.6f} s ({mean_time * 1000:.3f} ms)")
    print(f"  Median: {median_time:.6f} s ({median_time * 1000:.3f} ms)")
    print(f"  Min:    {min_time:.6f} s ({min_time * 1000:.3f} ms)")
    print(f"  Max:    {max_time:.6f} s ({max_time * 1000:.3f} ms)")
    print("\nPercentile Latencies:")
    print(f"  p50: {p50 * 1000:.3f} ms")
    print(f"  p90: {p90 * 1000:.3f} ms")
    print(f"  p95: {p95 * 1000:.3f} ms")
    print(f"  p99: {p99 * 1000:.3f} ms")
    print(f"\nThroughput: {throughput:.2f} samples/second")
    print(f"Total time for {len(timings)} iterations: {total_time:.2f} s")

    if sustainability_metrics is not None:
        print(
            f"\nSustainability Metrics (amortised over {sustainability_metrics['num_iterations_measured']} iterations):"
        )
        print(f"  Energy/Sample:    {sustainability_metrics['per_sample_energy_mWh']:.6f} mWh")
        print(
            f"  CO2/Sample:       {sustainability_metrics['per_sample_emissions_mgCO2eq']:.6f} mg CO2eq"
        )
        print(f"  Total Energy:     {sustainability_metrics['total_energy_kwh'] * 1000:.6f} Wh")
        print(
            f"  Total CO2:        {sustainability_metrics['total_emissions_kgCO2eq'] * 1000:.6f} g CO2eq"
        )
        if sustainability_metrics.get("country_iso_code"):
            print(
                f"  Grid Region:      {sustainability_metrics['country_iso_code']} / {sustainability_metrics.get('region', 'n/a')}"
            )

    # ==========================================================================
    # Save Metrics
    # ==========================================================================
    method_metrics = {
        # Timing metrics
        "latency": {
            "mean_s": mean_time,
            "std_s": std_time,
            "median_s": median_time,
            "min_s": min_time,
            "max_s": max_time,
            "mean_ms": mean_time * 1000,
            "std_ms": std_time * 1000,
        },
        "percentiles": {
            "p50_s": p50,
            "p90_s": p90,
            "p95_s": p95,
            "p99_s": p99,
            "p50_ms": p50 * 1000,
            "p90_ms": p90 * 1000,
            "p95_ms": p95 * 1000,
            "p99_ms": p99 * 1000,
        },
        "throughput": {
            "samples_per_second": throughput,
        },
        "sustainability": sustainability_metrics,
        "experiment_config": {
            "num_iterations": len(timings),
            "num_warmup_iterations": NUM_WARMUP_ITERATIONS,
            "input_size": input_size,
            "seed": seed,
            "dataset": dataset_name,
            "color_space": color_space,
            "color_transfer_method": color_transfer_method,
            "channels": channels,
        },
    }

    # Update metrics file
    if "metrics" not in metrics_data:
        metrics_data["metrics"] = {}
    metrics_data["metrics"][method_key] = method_metrics

    with open(metrics_file, "w") as f:
        json.dump(metrics_data, f, indent=4)

    print(f"\nMetrics saved to: {metrics_file}")
    print(f"\n{'=' * 70}")
    print("Done.")
    print(f"{'=' * 70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Measure inference speed of colorist color transfer methods",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # The published configuration: RGB, mean-std matching
  python experiments/inference_reporting.py \\
      --color_space rgb \\
      --color_transfer_method mean_std \\
      --dataset pathmnist \\
      --data_path /data \\
      --output_path /results

  # A different color space, or a different matching algorithm
  python experiments/inference_reporting.py \\
      --color_space ycbcr \\
      --color_transfer_method histogram \\
      --dataset pathmnist \\
      --data_path /data \\
      --output_path /results
        """,
    )

    # Color space and method
    parser.add_argument(
        "--color_space",
        type=str,
        required=True,
        choices=COLOR_SPACES,
        help="Color space for transfer",
    )
    parser.add_argument(
        "--color_transfer_method",
        type=str,
        default="mean_std",
        choices=COLOR_TRANSFER_METHODS,
        help="Color transfer method",
    )
    parser.add_argument(
        "--channels", type=int, nargs="+", default=[0, 1, 2], help="Channels to apply transfer on"
    )

    # Data parameters
    parser.add_argument("--data_path", type=str, required=True, help="Path to data directory")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument(
        "--output_path", type=str, required=True, help="Output path for saving metrics"
    )
    parser.add_argument("--input_size", type=int, default=256, help="Image size for processing")
    parser.add_argument(
        "--num_iterations",
        type=int,
        default=DEFAULT_NUM_ITERATIONS,
        help=f"Number of timed iterations (default: {DEFAULT_NUM_ITERATIONS})",
    )
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers")
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"Random seed (default: {DEFAULT_SEED})"
    )

    args = parser.parse_args()

    measure_inference_speed(
        color_space=args.color_space,
        color_transfer_method=args.color_transfer_method,
        channels=args.channels,
        data_path=args.data_path,
        dataset_name=args.dataset,
        output_path=args.output_path,
        input_size=args.input_size,
        num_iterations=args.num_iterations,
        seed=args.seed,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
