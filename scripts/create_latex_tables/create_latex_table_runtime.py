#!/usr/bin/env python3
"""Build the supplement's runtime / throughput / energy table from measured JSON.

Supplement section K compares *Colorist* against the deep generative baselines on
latency, throughput and energy. The measurements come from two drivers:

    scripts/inference_reporting/supplement_j_runtime.sh   # Colorist, CPU
    scripts/inference_reporting/reference_methods.sh      # baselines, CPU + GPU

They write to two different places, and neither knows about the other, so this
is the only thing that joins them:

    <results>/inference_speed/<dataset>/metrics.json            # baselines
    <results>/inference_speed_colorist/<dataset>/metrics.json   # Colorist

They also key their entries differently. The baselines use ``<method>_<device>``
(``adain_gpu``); *Colorist* is not a named method but a colour space and
matching rule, so it keys as ``<color_space>_<matching_method>``
(``rgb_mean_std``) with its device recorded in ``experiment_config`` instead.

The protocol the caption states, and this script enforces:

  * every baseline is reported on BOTH devices, in two blocks. The GPU block is
    how they are deployed and is the comparison the section leads with; the CPU
    block is the like-for-like one, against the only device *Colorist* has.
  * *Colorist* is CPU only, because it has no GPU implementation at all -- it is
    per-channel arithmetic in the DataLoader workers, so a GPU would sit idle.
    The asymmetry is the point and must not be quietly evened out, which is why
    its row sits at the foot of the CPU block rather than beside the GPU rows.

A row whose measurement is absent is printed as a visible gap and listed on
stderr. It is never silently dropped and never filled with a stand-in: this
project has already been bitten once by a metric that returned a plausible
placeholder instead of failing.

    python3 scripts/create_latex_tables/create_latex_table_runtime.py \
        --results /data/local/colorist/results_camera_ready
"""

import argparse
import json
import sys
from pathlib import Path

# Display name -> key stem in metrics.json. Order is the table's row order.
# The baselines are the subset the supplement skeleton lists; --all overrides.
BASELINES = [
    ("AdaIN", "adain"),
    ("Contrimix", "contrimix"),
    ("SGViTs", "sgvits"),
    ("StylizingViT", "stylizing_vit"),
    ("Modflows", "modflows"),
    ("WCT2", "wct2"),
]

# Every baseline the reference driver can measure, for --all.
ALL_BASELINES = [
    ("AdaIN", "adain"),
    ("ArtFlow", "artflow"),
    ("EFDM", "efdm"),
    ("IEContrAST", "iecontrast"),
    ("MAST", "mast"),
    ("SANET", "sanet"),
    ("Styleformer", "styleformer"),
    ("StyTr2", "stytr2"),
    ("Contrimix", "contrimix"),
    ("SGViTs", "sgvits"),
    ("StylizingViT", "stylizing_vit"),
    ("Modflows", "modflows"),
    ("WCT2", "wct2"),
]

# Venue tags, matching Table 2 of the main paper verbatim. The two tables list the
# same thirteen methods, so they carry the same labels or a reader has to work out
# that they are the same set. \venue is defined in main.tex and is in scope here,
# since the supplement is \input into that document.
VENUES = {
    "adain": "ICCV '17",
    "artflow": "CVPR '21",
    "efdm": "CVPR '22",
    "iecontrast": "NIPS '21",
    "mast": "ACM MM '20",
    "sanet": "CVPR '19",
    "styleformer": "ICCV '21",
    "stytr2": "CVPR '22",
    "contrimix": "COMPAY '24",
    "sgvits": "MICCAI '24",
    "stylizing_vit": "ISBI '26",
    "modflows": "AAAI '25",
    "wct2": "ICCV '19",
}

COLORIST_KEY = "rgb_mean_std"
COLORIST_LABEL = r"\emph{Colorist} (Ours, CPU)"

# Brace-protected on purpose. siunitx S columns treat a braced entry as literal
# text rather than trying to parse it as a number, and \cdot is a math-mode
# command that would error in a plain c column as well.
GAP = r"{$\cdot$}"


def cell(value: float | None, places: int) -> str:
    """A number, or a visible gap. Never a stand-in."""
    return GAP if value is None else f"{value:.{places}f}"


def latency_cell(value: float | None) -> str:
    """Latency in ms, at a FIXED two decimals for every row in the column.

    Uniform decimals per column are an explicit author decision (2026-09-08),
    taken so that values can be compared down a column by eye without mentally
    re-aligning them. Two things were traded away for it and are recorded here so
    the choice is not silently undone as a "fix":

    * Precision claims. Styleformer on CPU prints as 21158.19, which implies 10 us
      resolution on a 21-second measurement. It does not have that.
    * Table density. Fixed decimals widen the table from 427pt to about 491pt
      against a 347pt text block, taking the effective body font from 8.1pt to
      roughly 7.1pt.

    Two decimals, not one: at one decimal IEContrAST (3.16 ms) and SANET (3.18 ms)
    would both print 3.2 and become indistinguishable, which is exactly the
    comparison the uniformity is meant to serve.

    A side benefit: with every cell carrying the same decimals, plain right
    alignment puts the decimal points in a column already, so siunitx S columns
    would buy nothing here (and cost width, having been measured at 542pt).
    """
    return GAP if value is None else f"{value:.2f}"


def throughput_cell(value: float | None) -> str:
    """Throughput in it/s, fixed two decimals. See latency_cell.

    The cost here is the slowest row: Styleformer on CPU is 0.0473 it/s and prints
    as 0.05. The three sub-1 rows (0.05, 0.07, 0.11) still separate, so the column
    stays readable, but the third significant digit is gone.
    """
    return GAP if value is None else f"{value:.2f}"


def energy_cell(value: float | None) -> str:
    """Energy in mWh/sample, fixed four decimals. See latency_cell.

    Four rather than two because this column spans four orders of magnitude and
    the headline comparison lives at the bottom of it: *Colorist* at 0.0532
    against Contrimix at 0.0650. At two decimals those become 0.05 and 0.07 and
    the closest comparison in the paper would be lost to rounding.
    """
    return GAP if value is None else f"{value:.4f}"


def row_values(entry: dict | None) -> dict[str, float | None]:
    """Pull the table's columns out of one measurement entry."""
    if entry is None:
        return dict.fromkeys(
            ("res", "mean", "std", "p50", "p90", "p95", "p99", "throughput", "energy")
        )
    latency = entry.get("latency", {})
    pct = entry.get("percentiles", {})
    thr = entry.get("throughput", {})
    sus = entry.get("sustainability", {})
    cfg = entry.get("experiment_config", {})
    return {
        # The baselines are run at their own declared native resolution, which is
        # NOT a constant: 224 (Contrimix, SGViTs, StylizingViT), 256 (eight
        # methods) and 512 (Modflows, WCT2). The table has to print it, because
        # the two 512 rows are also the two largest energy ratios and a reader
        # who assumes a common resolution reads that gap as pure method cost.
        # *Colorist* has no native size of its own -- it is resolution-agnostic
        # arithmetic -- so its entry records the driver's input_size instead.
        "res": cfg.get("native_size", cfg.get("input_size")),
        "mean": latency.get("mean_ms"),
        "std": latency.get("std_ms"),
        "p50": pct.get("p50_ms"),
        "p90": pct.get("p90_ms"),
        "p95": pct.get("p95_ms"),
        "p99": pct.get("p99_ms"),
        "throughput": thr.get("samples_per_second"),
        # The driver already amortises energy per sample, so the table does not
        # re-derive it: run totals are not comparable across rows whose
        # iteration counts differ by device.
        "energy": sus.get("per_sample_energy_mWh"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", default="/data/local/colorist/results_camera_ready")
    parser.add_argument("--dataset", default="pathmnist")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Every measured baseline, not just the six the skeleton lists.",
    )
    args = parser.parse_args()

    root = Path(args.results)
    baseline_path = root / "inference_speed" / args.dataset / "metrics.json"
    colorist_path = root / "inference_speed_colorist" / args.dataset / "metrics.json"

    def read(path: Path) -> dict:
        if not path.is_file():
            print(f"! no measurements at {path}", file=sys.stderr)
            return {}
        with path.open() as handle:
            return json.load(handle).get("metrics", {})

    metrics = read(baseline_path)
    colorist_metrics = read(colorist_path)
    if not metrics and not colorist_metrics:
        return 1

    baselines = ALL_BASELINES if args.all else BASELINES
    missing: list[str] = []

    def block(device: str) -> list[tuple[str, dict[str, float | None]]]:
        out = []
        for label, stem in baselines:
            entry = metrics.get(f"{stem}_{device}")
            if entry is None:
                missing.append(f"{label} (expected key '{stem}_{device}')")
            venue = VENUES.get(stem)
            shown = f"{label} \\venue{{{venue}}}" if venue else label
            out.append((shown, row_values(entry)))
        return out

    gpu_rows = block("gpu")
    cpu_rows = block("cpu")

    colorist = colorist_metrics.get(COLORIST_KEY)
    if colorist is None:
        missing.append(f"Colorist (expected key '{COLORIST_KEY}')")
    else:
        # The asymmetry -- Colorist has no GPU implementation -- cannot be
        # confirmed from this file: unlike the reference entrypoint, the Colorist
        # one records no `device` in experiment_config, so there is nothing here
        # to check against. What guarantees it is the driver, which runs the
        # container with CUDA_VISIBLE_DEVICES="" and no --gpus
        # (supplement_j_runtime.sh). This warns only if a device key ever does
        # appear and says something other than cpu; absence is not evidence.
        device = colorist.get("experiment_config", {}).get("device")
        if device is not None and device != "cpu":
            print(
                f"! {COLORIST_KEY} reports device={device}, not cpu; the table "
                "claims a CPU measurement",
                file=sys.stderr,
            )

    def emit(label: str, values: dict[str, float | None]) -> None:
        res = values["res"]
        cells = [
            GAP if res is None else f"${int(res)}^2$",
            latency_cell(values["mean"]),
            latency_cell(values["p50"]),
            latency_cell(values["p90"]),
            latency_cell(values["p95"]),
            latency_cell(values["p99"]),
            throughput_cell(values["throughput"]),
            energy_cell(values["energy"]),
        ]
        print(f"{label} & " + " & ".join(cells) + r" \\")

    # Presentation below matches the hand-polished table in the supplement, so a
    # regeneration does not silently revert it: no vertical rules before the last
    # two columns, headers centred over right-aligned number columns, shaded block
    # labels, and method rows indented under their block heading.
    # Plain right-aligned columns, NOT siunitx S columns. S aligns on the decimal
    # separator, which looks tidier, but alignment requires reserving
    # max-integer-digits + max-decimal-digits in every cell of the column. These
    # columns span 1.5 ms to 21,158 ms, so that reservation is the same width as
    # fixed-decimal formatting and then some: measured 542pt with table-format and
    # 636pt without, against 456pt here. At \textwidth that is a 6.4pt or 5.5pt
    # effective body instead of 7.6pt. Tidiness and density are in direct conflict
    # when a column spans four orders of magnitude, and density won.
    print(r"\begin{tabular}{l|c|rrrrrrr}")
    print(r"\toprule")
    # Throughput and Energy are stacked over the two header rows rather than set
    # on one line. Their one-line forms were the widest cells in the table, and
    # the horizontal space they were holding is what the \venue tags now use, so
    # this table can carry the same venue labels as Table 2 of the main paper.
    print(
        r"\multirow{2.5}{*}{Method} & \multirow{2.5}{*}{Res.} & "
        r"\multicolumn{5}{c}{Latency (ms)} & "
        r"\multicolumn{1}{c}{\multirow{1.75}{*}{Throughput}} & "
        r"\multicolumn{1}{c}{\multirow{1.75}{*}{Energy}} \\"
    )
    print(r"\cmidrule(lr){3-7}")
    # No Std. The table already carries P50/P90/P95/P99, which describe the tail
    # directly, and these latency distributions are strongly skewed (Styleformer on
    # CPU: mean 21,158 ms, P99 21,905 ms), so a symmetric spread summary says less
    # than the percentiles beside it. Dropping it is also what lifts the \resizebox
    # scale from a 7.6pt effective body to 8.1pt, clearing the readability floor;
    # the method column and the \venue tags cost only 0.2pt by comparison, so this
    # is the column to lose if the table ever has to shrink again.
    heads = ["Mean", "P50", "P90", "P95", "P99", "(it/s)", "(mWh/sample)"]
    print(" & & " + " & ".join(rf"\multicolumn{{1}}{{c}}{{{h}}}" for h in heads) + r" \\")
    print(r"\midrule")

    # Two blocks, not one. The baselines are deployed on GPU, so that block is the
    # comparison the section leads with; the CPU block is the like-for-like one,
    # and *Colorist* sits at its foot because CPU is the only device it has.
    def block_label(text: str) -> None:
        print(rf"\rowcolor{{gray!15}} \multicolumn{{9}}{{l}}{{\textit{{{text}}}}} \\")

    block_label(r"GPU (NVIDIA RTX 6000 Ada), $10{,}000$ iterations")
    for label, values in gpu_rows:
        emit(rf"\: {label}", values)
    print(r"\midrule")
    block_label(r"CPU, $1{,}000$ iterations")
    for label, values in cpu_rows:
        emit(rf"\: {label}", values)
    print(r"\midrule")
    # Not indented: it is the row the table exists to place.
    emit(COLORIST_LABEL, row_values(colorist))

    print(r"\bottomrule")
    print(r"\end{tabular}")

    if missing:
        print(
            f"\n{len(missing)} row(s) have no measurement and are printed as '{GAP}':",
            file=sys.stderr,
        )
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
