"""Supplement section F: downstream accuracy against augmentation probability.

Two panels, mirroring the section's structure: per-dataset curves for the
twelve MedMNIST+ benchmarks on the left, and the aggregated MedMNIST+ curve
alongside the seven covariate-shift datasets on the right.

Every point is the mean over the three canonical seeds. The aggregate is
computed per seed and then averaged, so the shaded band is variation between
seeds rather than between datasets.

Usage:
    python experiments/create_supplement_figure_probability.py \
        --metrics /data/local/colorist/results_camera_ready/classifier_evaluation/metrics.json \
        --output  paper/figures/ablation_probability.pdf
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

SEEDS = ("265017005", "133560673", "71397589")
PROBABILITIES = [0] + list(range(5, 105, 5))
CLASSIFIER = "densenet121"

# Colourblind-safe (Okabe-Ito), consistent ordering across both panels.
PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#B79F00",
    "#332288",
    "#661100",
    "#8C564B",
    "#17BECF",
    "#999933",
]

MEDMNIST_DISPLAY = {
    "bloodmnist": "Blood",
    "breastmnist": "Breast",
    "chestmnist": "Chest",
    "dermamnist": "Derma",
    "octmnist": "OCT",
    "organamnist": "Organ-A",
    "organcmnist": "Organ-C",
    "organsmnist": "Organ-S",
    "pathmnist": "Path",
    "pneumoniamnist": "Pneumonia",
    "retinamnist": "RetinaMNIST",
    "tissuemnist": "Tissue",
}

DISPLAY = {
    "bone_marrow_smears_and_peripheral_blood": "Bone Marrow",
    "peripheral_blood": "Peripheral Blood",
    "camelyon17wilds": "Camelyon17",
    "fitzpatrick17k": "Fitzpatrick17k",
    "epistr": "Epi-Str",
    "retina": "Retina",
    "ddi": "DDI",
}


def _cell(metrics: dict, dataset: str, probability: int) -> dict[str, float]:
    """Per-seed test balanced accuracy for one (dataset, probability)."""
    key = "none" if probability == 0 else f"color_transfer-rgb-direct-mean_std-{probability}percent"
    return {
        seed: value["test"]["balanced_accuracy"]
        for seed, value in metrics[dataset][CLASSIFIER][key].items()
    }


def _curve(metrics: dict, dataset: str) -> list[float]:
    return [st.mean(_cell(metrics, dataset, p).values()) for p in PROBABILITIES]


def _aggregate(metrics: dict, group: list[str]) -> tuple[list[float], list[float]]:
    """Mean and between-seed std of the group average, seed-wise."""
    means, stds = [], []
    for p in PROBABILITIES:
        per_seed = [st.mean([_cell(metrics, ds, p)[s] for ds in group]) for s in SEEDS]
        means.append(st.mean(per_seed))
        stds.append(st.stdev(per_seed))
    return means, stds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text())["metrics"]
    medmnist = sorted(d for d in metrics if d.endswith("mnist"))
    ood = sorted(d for d in metrics if not d.endswith("mnist"))

    # Design at FINAL PRINT SIZE. The LLNCS text block is 347.12pt = 4.8in and the
    # figure is included at \textwidth, so anything wider is scaled down and every
    # font with it. This was figsize=(11, 4.0), i.e. a 0.44x scale that printed the
    # 8pt legend at ~3.5pt and made it unreadable. Keep width at 4.8 so what is set
    # here is what lands on the page.
    fig, (left, right) = plt.subplots(1, 2, figsize=(4.8, 3.9))

    for i, ds in enumerate(medmnist):
        left.plot(
            PROBABILITIES,
            _curve(metrics, ds),
            color=PALETTE[i % len(PALETTE)],
            linewidth=1.4,
            label=MEDMNIST_DISPLAY[ds],
        )
    left.set_xlabel("Augmentation probability (%)", fontsize=8)
    left.set_ylabel("Test balanced accuracy", fontsize=8)
    # Below the axes, not inside them: at "lower left" the twelve entries sat on
    # top of the curves they label and overprinted each other.
    left.legend(
        ncol=2,
        fontsize=6,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        handlelength=1.4,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    mm_mean, mm_std = _aggregate(metrics, medmnist)
    right.plot(
        PROBABILITIES, mm_mean, color="#000000", linewidth=2.2, label="MedMNIST+ (n=12)", zorder=5
    )
    right.fill_between(
        PROBABILITIES,
        [m - s for m, s in zip(mm_mean, mm_std, strict=True)],
        [m + s for m, s in zip(mm_mean, mm_std, strict=True)],
        color="#000000",
        alpha=0.15,
        linewidth=0,
        zorder=4,
    )
    # The OOD aggregate is the curve section D leads with (0.395 -> 0.544 at 30%).
    # It was absent, so the section's headline number could not be read off the
    # figure at all, only the per-dataset curves it averages. Same treatment as
    # the MedMNIST+ aggregate, dashed so the two are separable in grayscale.
    ood_mean, ood_std = _aggregate(metrics, ood)
    right.plot(
        PROBABILITIES,
        ood_mean,
        color="#444444",
        linewidth=2.2,
        linestyle="--",
        label="OOD (n=7)",
        zorder=5,
    )
    right.fill_between(
        PROBABILITIES,
        [m - s for m, s in zip(ood_mean, ood_std, strict=True)],
        [m + s for m, s in zip(ood_mean, ood_std, strict=True)],
        color="#444444",
        alpha=0.15,
        linewidth=0,
        zorder=4,
    )

    for i, ds in enumerate(ood):
        right.plot(
            PROBABILITIES,
            _curve(metrics, ds),
            color=PALETTE[i % len(PALETTE)],
            linewidth=1.0,
            alpha=0.75,
            label=DISPLAY.get(ds, ds),
        )
    right.set_xlabel("Augmentation probability (%)", fontsize=8)
    right.set_ylabel("Test balanced accuracy", fontsize=8)
    right.legend(
        ncol=2,
        fontsize=6,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        handlelength=1.4,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    for ax in (left, right):
        # The adopted operating point. It was an unlabelled dotted line, which a
        # reader has no way to identify; the caption cannot carry it either,
        # because it is the one mark that has to be read off the axis.
        ax.axvline(30, color="#999999", linestyle=":", linewidth=1.0, zorder=1)
        ax.annotate(
            "30%",
            xy=(30, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(2, -8),
            textcoords="offset points",
            fontsize=6,
            color="#666666",
        )
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        # BOTH panels carry the same vertical scale, so curve steepness is
        # comparable across them. They used to be autoscaled independently
        # (left 0.31-0.99, right 0.16-0.96), which made the same slope look
        # different on either side. Set explicitly rather than via sharey=True,
        # which would strip the right panel's tick labels and leave it unreadable
        # on its own. The measured union of all curves is 0.16-0.99.
        ax.set_ylim(0.15, 1.0)
        ax.set_yticks([round(0.2 + 0.1 * i, 1) for i in range(9)])
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
