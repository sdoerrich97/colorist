#!/usr/bin/env python3
"""Report which sweep invocations a results tree already holds, and what is left.

The colour-space and reference-method sweeps are long enough (~22 min per
invocation, measured) that they get interrupted: a power cut, a failed
invocation, a driver that was never run. Because the drivers merge into
metrics.json rather than overwriting it, the tree itself is the record of what
survived. This reads that record.

Pair it with the resume guard in the drivers (``_completed.py``): this says how
much is left, the guard makes re-running a driver cost only that much.

    python3 scripts/color_transfer/scan_completion.py color_space
    python3 scripts/color_transfer/scan_completion.py reference --missing

``--missing`` lists the outstanding invocations instead of just counting them.
"""

import argparse
import json
from pathlib import Path

DATASETS = [
    "epistr",
    "camelyon17wilds",
    "fitzpatrick17k",
    "ddi",
    "bloodmnist",
    "breastmnist",
    "chestmnist",
    "dermamnist",
    "octmnist",
    "organamnist",
    "organcmnist",
    "organsmnist",
    "pathmnist",
    "pneumoniamnist",
    "retinamnist",
    "tissuemnist",
    "peripheral_blood",
    "bone_marrow_smears_and_peripheral_blood",
    "retina",
]
SEEDS = [71397589, 133560673, 265017005]

# Order matches the dispatchers, so "what is left" reads in the order it will run.
COLOR_SPACES = [
    "rgb",
    "hed",
    "hsi",
    "hsd",
    "hsv",
    "lab",
    "lch",
    "luv",
    "ycbcr",
    "ydbdr",
    "yiq",
    "ypbpr",
    "yuv",
]
MATCHING_METHODS = ["mean_std", "histogram", "ehm"]
REFERENCE_METHODS = [
    "adain",
    "artflow",
    "iecontrast",
    "efdm",
    "mast",
    "sanet",
    "styleformer",
    "stytr2",
    "contrimix",
    "sgvits",
    "stylizing_vit",
    "modflows",
    "wct2",
]

# artfid and gatys_style_loss are legitimately null on some runs; this one is not.
PROBE = "wasserstein_distance"

# What compute_fid() silently returns when the Inception model is unavailable or
# the computation throws (experiments/metrics/color_metrics.py). A recorded FID of
# exactly this value is a placeholder, and so is the ArtFID derived from it.
FID_FALLBACK = 100.0

# Measured from output-directory mtimes across the August 2026 camera-ready
# sweep, not from the optimistic estimate in the driver comments.
MINUTES_PER_INVOCATION = 22


def recorded_seeds(
    data: dict | None, split: str, keys: list[str], reject_fid_fallback: bool = False
) -> set[int]:
    """Seeds whose probe metric is present at their index in ``run_seeds``.

    ``reject_fid_fallback`` additionally drops seeds whose FID is the 100.0
    fallback. Such an invocation is recorded but its FID and ArtFID are
    placeholders, so it must not count as coverage when deciding what still
    needs computing.
    """
    if data is None:
        return set()
    node = data.get("metrics", {}).get(split, {})
    for key in keys:
        if not isinstance(node, dict):
            return set()
        node = node.get(key, {})
    values = node.get(PROBE) if isinstance(node, dict) else None
    if not isinstance(values, list):
        return set()
    fid = node.get("fid") if isinstance(node, dict) else None
    seeds = set()
    for index, seed in enumerate(data.get("run_seeds", [])):
        if index >= len(values) or values[index] is None:
            continue
        # Mirrors _completed.py: a FID list shorter than run_seeds means the
        # value was never written, which is as incomplete as a null one. Keeping
        # the two in step is what makes the scan agree with what the drivers
        # will actually re-run.
        if reject_fid_fallback and (
            not isinstance(fid, list)
            or index >= len(fid)
            or fid[index] is None
            or fid[index] == FID_FALLBACK
        ):
            continue
        seeds.add(seed)
    return seeds


def load(root: Path, section: str, dataset: str) -> dict | None:
    path = root / section / f"{dataset}-{dataset}_pairwise" / "metrics.json"
    if not path.is_file():
        return None
    try:
        with path.open() as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None


def report_fid_fallbacks(
    cache: dict, root: Path, section: str, split: str, outer: list[str], inner: list[str | None]
) -> None:
    """List invocations whose FID is the 100.0 fallback rather than a measurement."""
    hits = []
    for name in outer:
        for dataset, data in cache.items():
            if data is None:
                continue
            for method in inner:
                node = data.get("metrics", {}).get(split, {}).get(name, {})
                if method is not None:
                    node = node.get(method, {})
                values = node.get("fid") if isinstance(node, dict) else None
                if not isinstance(values, list):
                    continue
                for index, seed in enumerate(data.get("run_seeds", [])):
                    if index < len(values) and values[index] == 100.0:
                        hits.append((name, dataset, method, seed))
    print(f"{root}/{section}  split={split}\n")
    print(f"  {len(hits)} invocation(s) have no usable FID (the 100.0 stand-in, or null).")
    print("  Their FID and ArtFID are placeholders or absent, not measurements.\n")
    for name, dataset, method, seed in hits:
        print("  " + "\t".join(x for x in (name, dataset, method, str(seed)) if x))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sweep", choices=["color_space", "reference"])
    parser.add_argument(
        "--results",
        default="/data/local/colorist/results_camera_ready",
        help="Results tree to scan (default: the camera-ready tree)",
    )
    parser.add_argument("--split", default="train-train")
    parser.add_argument(
        "--missing",
        action="store_true",
        help="List the outstanding invocations, not just the counts",
    )
    parser.add_argument(
        "--merge-with",
        metavar="TREE",
        help="Second results tree to count as coverage. An invocation "
        "present in either tree is treated as done, so this answers "
        "'what has never been computed anywhere' rather than 'what "
        "is missing from this tree'. The two trees were shown to "
        "agree to <0.3%% relative on 502 overlapping invocations, "
        "with the exception of FID fallbacks (see --fid-fallbacks).",
    )
    parser.add_argument(
        "--fid-fallbacks",
        action="store_true",
        help="Instead of coverage, list invocations whose FID is exactly "
        "100.0, the silent fallback compute_fid() returns when the "
        "Inception model is unavailable or the computation throws. "
        "Those values, and the ArtFID derived from them, are "
        "placeholders and must be recomputed.",
    )
    args = parser.parse_args()

    root = Path(args.results)
    if args.sweep == "color_space":
        section, outer = "color_space", COLOR_SPACES
        inner: list[str | None] = list(MATCHING_METHODS)
    else:
        section, outer = "color_transfer", REFERENCE_METHODS
        inner = [None]

    cache = {dataset: load(root, section, dataset) for dataset in DATASETS}
    other = Path(args.merge_with) if args.merge_with else None
    cache_other = {dataset: load(other, section, dataset) for dataset in DATASETS} if other else {}

    if args.fid_fallbacks:
        report_fid_fallbacks(cache, root, section, args.split, outer, inner)
        return

    missing: list[tuple[str, str, str | None, int]] = []
    for name in outer:
        for dataset in DATASETS:
            for method in inner:
                keys = [name] if method is None else [name, method]
                have = recorded_seeds(cache[dataset], args.split, keys, reject_fid_fallback=True)
                if other:
                    have |= recorded_seeds(
                        cache_other.get(dataset), args.split, keys, reject_fid_fallback=True
                    )
                missing.extend((name, dataset, method, seed) for seed in SEEDS if seed not in have)

    per_name = len(DATASETS) * len(inner) * len(SEEDS)
    print(f"{root}/{section}  split={args.split}")
    if other:
        print(f"merged with {other}/{section}")
    print()
    for name in outer:
        gap = sum(1 for entry in missing if entry[0] == name)
        bar = "#" * round(20 * (per_name - gap) / per_name)
        print(f"  {name:<14} {per_name - gap:>4}/{per_name}  {bar:<20}")

    total = len(outer) * per_name
    hours = len(missing) * MINUTES_PER_INVOCATION / 60
    print(
        f"\n  outstanding: {len(missing)} of {total} invocations"
        f"  (~{hours:.0f} GPU-hours at {MINUTES_PER_INVOCATION} min each)"
    )

    if args.missing:
        print()
        for name, dataset, method, seed in missing:
            fields = [name, dataset] + ([method] if method else []) + [str(seed)]
            print("  " + "\t".join(fields))


if __name__ == "__main__":
    main()
