#!/usr/bin/env python3
"""Ask whether one sweep invocation is already recorded in a merged metrics.json.

The sweep drivers merge into one metrics.json per dataset rather than
overwriting it, which is what makes a crashed sweep resumable at all. Without a
guard, though, resuming means re-running the driver from the top and
recomputing every finished invocation: at the ~22 min per invocation these
sweeps actually take, restarting the colour-space sweep after a power cut burns
weeks of GPU time reproducing numbers that are already on disk.

Metrics are stored as one list per metric, positionally indexed by the seed's
position in ``run_seeds`` (see ``update_metrics_with_seed_run`` in
``experiments/color_transfer.py``), so a recorded invocation is one whose probe
metric is non-null at that seed's index.

Exit 0 -> already recorded; the caller should skip this invocation.
Exit 1 -> missing, unreadable, or incomplete; the caller should run it.
"""

import argparse
import json
import sys
from pathlib import Path

# The value compute_fid() used to return when the Inception model was
# unavailable. It no longer does (it raises), but the results trees still
# contain it and those invocations must be recomputed.
FID_FALLBACK = 100.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, help="Path to the dataset's metrics.json")
    parser.add_argument(
        "--also",
        default=None,
        help="Second metrics.json to count as coverage. Lets a sweep "
        "write into a fresh tree while skipping what an older tree "
        "already holds.",
    )
    parser.add_argument("--split", required=True, help="Split key, e.g. train-train")
    parser.add_argument(
        "--keys",
        required=True,
        nargs="+",
        help="Nesting below the split: '<color_space> <matching_method>' for the "
        "colour-space sweep, '<method>' for the reference-method sweep",
    )
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--probe",
        default="wasserstein_distance",
        help="Metric used to decide completeness. Must be one that is always "
        "computed: artfid and gatys_style_loss are legitimately null on some "
        "runs and would make a finished invocation look missing.",
    )
    args = parser.parse_args()

    for candidate in (args.metrics, args.also):
        if candidate and is_recorded(Path(candidate), args):
            return 0
    return 1


def is_recorded(path: Path, args: argparse.Namespace) -> bool:
    if not path.is_file():
        return False

    try:
        with path.open() as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, OSError):
        # A metrics.json truncated by the same crash we are resuming from is a
        # reason to recompute, not to abort the sweep.
        return False

    run_seeds = data.get("run_seeds", [])
    if args.seed not in run_seeds:
        return False
    index = run_seeds.index(args.seed)

    node = data.get("metrics", {}).get(args.split, {})
    for key in args.keys:
        if not isinstance(node, dict):
            return False
        node = node.get(key, {})

    values = node.get(args.probe) if isinstance(node, dict) else None
    if not isinstance(values, list) or index >= len(values) or values[index] is None:
        return False

    # An invocation whose FID is missing or is the old 100.0 stand-in is not
    # done, however complete the rest of its metrics look: FID feeds ArtFID,
    # the primary metric of the paper's statistics.
    #
    # "Missing" has to include a list SHORTER than run_seeds, not just a null at
    # the index. When the FID step dies the value is never appended, so the list
    # simply ends early, and a guard that only checked `index < len(fid)` read
    # that as complete. It hid a cell with no FID and no ArtFID behind a full
    # progress bar: hed/histogram/retina/265017005, lost to a GPU OOM on
    # 2026-09-02 and only found by auditing the tree by hand on 2026-09-06.
    fid = node.get("fid")
    if not isinstance(fid, list) or index >= len(fid):
        return False
    if fid[index] is None or fid[index] == FID_FALLBACK:
        return False
    return True


if __name__ == "__main__":
    sys.exit(main())
