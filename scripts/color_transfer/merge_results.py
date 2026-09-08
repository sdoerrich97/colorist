#!/usr/bin/env python3
"""Merge two results trees into a third that the table generators can read.

The camera-ready sweep rebuilt part of the results with the cleaned code, and the
two trees were shown to agree to <0.3% relative on the 502 invocations they share.
The numbers that are *not* interchangeable are the FID stand-ins: 45 invocations in
the original tree recorded a fabricated FID of exactly 100.0, and the ArtFID derived
from them is off by -62% to +25%. Recomputing those means the corrected values live
in one tree and everything else in the other, while
`experiments/create_latex_table_color_space.py` reads a single `--results_dir`.

This writes a third tree of metrics.json files, preferring the overlay wherever it
holds a usable invocation. Neither input is modified.

Merging happens per **invocation** (colour space / method / seed), never per metric:
ArtFID is a function of that run's FID and LPIPS, so taking one metric from each tree
would produce a row that no single run ever produced.

    python3 scripts/color_transfer/merge_results.py color_space \\
        --base    /data/local/colorist/results \\
        --overlay /data/local/colorist/results_camera_ready \\
        --out     /data/local/colorist/results_merged
"""

import argparse
import json
from pathlib import Path

SEEDS = [71397589, 133560673, 265017005]
PROBE = "wasserstein_distance"
FID_FALLBACK = 100.0
SECTIONS = {"color_space": "color_space", "reference": "color_transfer"}


def usable(node: dict, index: int) -> bool:
    """Is this seed's invocation present, and its FID a measurement?"""
    values = node.get(PROBE)
    if not isinstance(values, list) or index >= len(values) or values[index] is None:
        return False
    fid = node.get("fid")
    if isinstance(fid, list) and index < len(fid):
        if fid[index] is None or fid[index] == FID_FALLBACK:
            return False
    return True


def walk(data: dict | None):
    """Yield (split, keys, node, seed_index_of) for every method-level node."""
    if data is None:
        return
    seeds = data.get("run_seeds", [])
    for split, by_space in data.get("metrics", {}).items():
        for k1, level in by_space.items():
            if not isinstance(level, dict):
                continue
            # Reference trees nest one level shallower than colour-space trees.
            if PROBE in level:
                yield split, (k1,), level, seeds
            else:
                for k2, node in level.items():
                    if isinstance(node, dict):
                        yield split, (k1, k2), node, seeds


def load(root: Path, name: str) -> dict | None:
    path = root / name / "metrics.json"
    if not path.is_file():
        return None
    with path.open() as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep", choices=sorted(SECTIONS))
    parser.add_argument("--base", required=True, help="Tree used where the overlay has nothing")
    parser.add_argument("--overlay", required=True, help="Tree that wins where it has a usable run")
    parser.add_argument("--out", required=True, help="Tree to write (created; inputs untouched)")
    args = parser.parse_args()

    section = SECTIONS[args.sweep]
    base_dir, over_dir = Path(args.base) / section, Path(args.overlay) / section
    out_dir = Path(args.out) / section
    out_dir.mkdir(parents=True, exist_ok=True)

    from_overlay = from_base = 0
    still_fake: dict[str, int] = {}

    datasets = sorted({p.name for p in base_dir.glob("*_pairwise")}
                      | {p.name for p in over_dir.glob("*_pairwise")})

    for name in datasets:
        base, over = load(base_dir, name), load(over_dir, name)
        merged: dict = {
            "experiment_config": (over or base or {}).get("experiment_config", {}),
            "run_seeds": list(SEEDS),
            "metrics": {},
            "_merge": {"base": str(base_dir), "overlay": str(over_dir)},
        }

        # Index both trees by (split, keys, seed) so positional order cannot matter.
        table: dict = {}
        for source, data in (("base", base), ("overlay", over)):
            for split, keys, node, seeds in walk(data):
                for index, seed in enumerate(seeds):
                    table.setdefault((split, keys, seed), {})[source] = (node, index)

        for (split, keys, seed), sources in sorted(table.items(), key=lambda kv: str(kv[0])):
            pick = None
            if "overlay" in sources and usable(*sources["overlay"]):
                pick, origin = sources["overlay"], "overlay"
            elif "base" in sources:
                pick, origin = sources["base"], "base"
            if pick is None:
                continue
            node, index = pick
            if not usable(node, index):
                if node.get(PROBE) is None:
                    continue
                still_fake[split] = still_fake.get(split, 0) + 1
            from_overlay, from_base = (from_overlay + 1, from_base) if origin == "overlay" \
                else (from_overlay, from_base + 1)

            target = merged["metrics"].setdefault(split, {})
            for key in keys[:-1]:
                target = target.setdefault(key, {})
            target = target.setdefault(keys[-1], {})
            out_index = SEEDS.index(seed)
            for metric, values in node.items():
                if not isinstance(values, list) or index >= len(values):
                    continue
                slot = target.setdefault(metric, [None] * len(SEEDS))
                slot[out_index] = values[index]

        target_dir = out_dir / name
        target_dir.mkdir(parents=True, exist_ok=True)
        with (target_dir / "metrics.json").open("w") as handle:
            json.dump(merged, handle, indent=2)

    print(f"wrote {out_dir}")
    print(f"  invocations from overlay : {from_overlay}")
    print(f"  invocations from base    : {from_base}")
    if still_fake:
        print("  still carrying an unusable FID (placeholder or null), by split:")
        for split, count in sorted(still_fake.items()):
            note = "  <- the split the paper reports" if split == "train-train" else ""
            print(f"    {split:<12} {count}{note}")
    else:
        print("  every merged invocation has a measured FID")


if __name__ == "__main__":
    main()
