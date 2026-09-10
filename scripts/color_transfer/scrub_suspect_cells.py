#!/usr/bin/env python3
"""Null result cells written while the hardware was faulty, so a re-run recomputes them.

The workstation's CPU degraded (a Raptor Lake Vmin Shift fault) and the
corruption reached userspace: objects were correct when stored and wrong when
read. Values written in that window are
therefore untrustworthy even though they look like ordinary floats.

Re-running a driver does NOT fix them. The resume guard (``_completed.py``)
treats a cell as done when its probe metric is non-null at that seed's index,
and a recorded-but-corrupt value is indistinguishable from a recorded-good one,
so the driver skips it. Clearing the cell is the only manual step: once it is
null the guard reports the invocation as missing, and
``update_metrics_with_seed_run`` (experiments/color_transfer.py) overwrites in
place at the seed index.

Do not reach for ``COLORIST_FORCE=1`` instead. It is per-driver, so forcing the
affected datasets recomputes every colour space and method for them: 351
invocations against the 28 this clears.

The suspect set is derived, not hardcoded, so this stays usable after the next
crash: candidate files are those whose metrics.json was last written inside the
fault window, narrowed to the keys the sweeps actually had in flight, minus any
cell a known-good reference tree corroborates bit-for-bit.

--keys is load-bearing and nothing else can check it. A metrics.json holds every
colour space for its dataset and mtime is a whole-file property, so the files
touched during the window also contain cells from earlier, healthy campaigns:
naming a key that was NOT in flight clears good data. Passing --keys hsi for the
2026-09-01 window offers up 27 complete cells, about 10 GPU-hours, and the
reference tree cannot object because it holds no colour-space file for those
three datasets at all.

Hence the interlock: --apply also requires --expect N, the count the dry run
printed. Anything that shifts the set (a mistyped key, a wider window, a tree
that moved underneath) changes the count and aborts the run.

    # 1. see what the 2026-09-01 panic put at risk
    python3 scripts/color_transfer/scrub_suspect_cells.py \
        --experiment color_space --since 2026-09-01 --until 2026-09-02 \
        --keys rgb hed --corroborate-with /data/local/colorist/results

    # 2. clear exactly what step 1 listed
    ... --apply --expect 20
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

DEFAULT_RESULTS = "/data/local/colorist/results_camera_ready"

# Must match _completed.py: artfid and gatys_style_loss are legitimately null on
# some runs, so neither can decide whether a cell is recorded.
PROBE = "wasserstein_distance"

# The value compute_fid() used to return when the Inception model was
# unavailable. The guard rejects it, so a cell carrying it is already treated as
# missing and clearing it changes nothing.
FID_FALLBACK = 100.0


def parse_moment(text: str) -> datetime:
    """Accept a date or a full timestamp, so --since 2026-09-01 just works."""
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"cannot read {text!r} as a date or timestamp (try 2026-09-01 or '2026-09-01 20:02:36')"
    )


def find_cells(node: dict, prefix: list[str]) -> list[tuple[list[str], dict]]:
    """Every metric-bearing node at or below ``node``, with its key path.

    The colour-space sweep nests colour space -> matching method, the
    reference-method sweep nests method only. Descending until the lists appear
    handles both without the caller saying which shape it passed.
    """
    if any(isinstance(value, list) for value in node.values()):
        return [(prefix, node)]

    found: list[tuple[list[str], dict]] = []
    for key, value in node.items():
        if isinstance(value, dict):
            found.extend(find_cells(value, prefix + [key]))
    return found


def value_at(cell: dict, metric: str, index: int):
    """The recorded value, or None if the list is short or the metric absent."""
    values = cell.get(metric)
    if not isinstance(values, list) or index >= len(values):
        return None
    return values[index]


def blocks_rerun(cell: dict, index: int) -> bool:
    """Whether the guard would call this cell done and skip the invocation.

    Mirrors _completed.py:is_recorded. A cell that already fails this is
    recomputed with or without us; it is still scrubbed, so no corrupt number
    sits on disk in the meantime, but it is reported separately because it is
    not what makes the scrub necessary.
    """
    if value_at(cell, PROBE, index) is None:
        return False
    fid = value_at(cell, "fid", index)
    if cell.get("fid") is not None and (fid is None or fid == FID_FALLBACK):
        return False
    return True


def corroborated(reference: dict | None, split: str, keys: list[str], seed: int, observed) -> bool:
    """True when a known-good tree holds exactly this value for this cell.

    Bit-for-bit only. These runs are deterministic per seed, so an exact match
    against a tree written on healthy hardware clears the cell; anything else
    leaves it suspect.
    """
    if reference is None or observed is None:
        return False
    run_seeds = reference.get("run_seeds", [])
    if seed not in run_seeds:
        return False

    node = reference.get("metrics", {}).get(split, {})
    for key in keys:
        if not isinstance(node, dict):
            return False
        node = node.get(key, {})
    if not isinstance(node, dict):
        return False

    return value_at(node, PROBE, run_seeds.index(seed)) == observed


def load(path: Path) -> dict | None:
    try:
        with path.open() as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"Results tree to scrub (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument("--experiment", required=True, choices=["color_space", "color_transfer"])
    parser.add_argument("--split", default="train-train")
    parser.add_argument(
        "--since",
        required=True,
        type=parse_moment,
        help="Start of the fault window. Only files written at or after this are candidates.",
    )
    parser.add_argument(
        "--until",
        type=parse_moment,
        default=None,
        help="End of the fault window (default: no upper bound).",
    )
    parser.add_argument(
        "--keys",
        required=True,
        nargs="+",
        help="Keys the sweeps had in flight during the window, e.g. "
        "'rgb hed' for the colour-space sweep or 'modflows' for "
        "the reference-method sweep. A colour space covers every "
        "matching method below it.",
    )
    parser.add_argument(
        "--corroborate-with",
        default=None,
        help="Results tree written on healthy hardware. A cell whose "
        "value matches it bit-for-bit is left alone.",
    )
    parser.add_argument(
        "--apply", action="store_true", help="Write the changes. Without it nothing is modified."
    )
    parser.add_argument(
        "--expect",
        type=int,
        default=None,
        help="The cell count the dry run printed. Required with --apply: if the "
        "set has shifted since, the run aborts having written nothing.",
    )
    parser.add_argument(
        "--backup-suffix",
        default=None,
        help="Suffix for the per-file backup (default: .bak-<now>).",
    )
    args = parser.parse_args()
    if args.apply and args.expect is None:
        parser.error(
            "--apply requires --expect N, the cell count from the dry run. Run "
            "without --apply first and pass the number it reports."
        )

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = args.backup_suffix or f".bak-{stamp}"

    root = Path(args.results) / args.experiment
    if not root.is_dir():
        parser.error(f"no such results tree: {root}")
    reference_root = (
        Path(args.corroborate_with) / args.experiment if args.corroborate_with else None
    )

    # mtime is a whole-file property, so a file qualifies if its LAST write lands
    # in the window. That makes the candidate set a superset: cells written in an
    # earlier, healthy campaign share the file. Deliberate, and cheaper than
    # separating them.
    since = args.since.timestamp()
    until = (
        args.until.timestamp() + 86400
        if args.until and args.until.time() == datetime.min.time()
        else args.until.timestamp()
        if args.until
        else None
    )

    print(f"tree      {root}")
    print(f"window    {args.since}" + (f" .. {args.until}" if args.until else " onwards"))
    print(f"keys      {' '.join(args.keys)}   split={args.split}")
    print(f"reference {reference_root or '(none, every recorded cell is suspect)'}")
    print(f"mode      {'APPLY, files will be rewritten' if args.apply else 'dry run'}\n")

    scrubbed = blocking = trusted = 0

    # Survey every file before writing any of them, so --expect can veto the
    # whole run. A partial scrub is the one outcome worth engineering against:
    # it leaves the tree in a state no dry run describes.
    staged: list[tuple[Path, dict, list[tuple[list[str], dict, int, int]]]] = []

    for path in sorted(root.glob("*/metrics.json")):
        mtime = path.stat().st_mtime
        if mtime < since or (until is not None and mtime >= until):
            continue

        data = load(path)
        if data is None:
            print(f"! unreadable, left alone: {path}")
            continue

        run_seeds = data.get("run_seeds", [])
        split_node = data.get("metrics", {}).get(args.split, {})
        reference = None
        if reference_root is not None:
            reference = load(reference_root / path.parent.name / "metrics.json")

        pending: list[tuple[list[str], dict, int, int]] = []
        notes: list[str] = []

        for key in args.keys:
            node = split_node.get(key)
            if not isinstance(node, dict):
                continue
            for tail, cell in find_cells(node, [key]):
                for index, seed in enumerate(run_seeds):
                    observed = value_at(cell, PROBE, index)
                    if observed is None:
                        continue
                    if corroborated(reference, args.split, tail, seed, observed):
                        trusted += 1
                        continue
                    guard = blocks_rerun(cell, index)
                    blocking += guard
                    pending.append((tail, cell, index, seed))
                    notes.append(
                        f"    {'/'.join(tail):22s} seed {seed} (index {index})  "
                        f"{PROBE}={observed}" + ("" if guard else "   [already fails the guard]")
                    )

        if not pending:
            continue

        scrubbed += len(pending)
        staged.append((path, data, pending))
        print(f"  {path.parent.name}  ({datetime.fromtimestamp(mtime):%Y-%m-%d %H:%M:%S})")
        for line in notes:
            print(line)
        print()

    print(
        f"{scrubbed} cells across {len(staged)} files"
        f"{'' if args.apply else ' would be'} scrubbed"
        f"; {blocking} of them {'are' if not args.apply else 'were'} blocking a re-run"
    )
    if trusted:
        print(f"{trusted} left alone, corroborated bit-for-bit by the reference tree")

    if not args.apply:
        if scrubbed:
            print(
                f"\ndry run: nothing was written. Re-run with "
                f"--apply --expect {scrubbed} to clear them."
            )
        return 0

    if scrubbed != args.expect:
        print(
            f"\nABORTED, nothing written: --expect {args.expect} but found {scrubbed}. "
            "The set has shifted since the dry run (check --keys, --since/--until and "
            "the tree). Re-run the dry run and confirm the new set is the one you want."
        )
        return 1

    # Null every metric in the cell, not just the probe. All of them came out of
    # the same corrupt invocation, and the re-run rewrites all of them.
    for path, data, pending in staged:
        for _tail, cell, index, _seed in pending:
            for values in cell.values():
                if isinstance(values, list) and index < len(values):
                    values[index] = None

        backup = path.with_name(path.name + suffix)
        shutil.copy2(path, backup)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w") as handle:
            json.dump(data, handle, indent=4)
        tmp.replace(path)
        print(f"cleared {path.parent.name}, backup at {backup.name}")

    print(f"\n{scrubbed} cells cleared. The drivers will now recompute them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
