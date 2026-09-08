#!/bin/bash
# ============================================================================
# Supplement Section J: runtime, throughput and latency
# ============================================================================
# Measures Colorist against the deep generative baselines from Table 2.
#
# THE ASYMMETRY IS THE POINT, so it is worth stating plainly rather than
# hiding behind a single number:
#
#   Colorist has no GPU implementation. It is per-channel numpy arithmetic that
#   runs in the DataLoader worker processes. Handing it a CUDA tensor returns a
#   CPU tensor, because the dispatch converts to numpy on the way in. So
#   "Colorist on GPU" is not a thing that exists to be measured.
#
#   The baselines are neural networks. They are measured on both GPU (how they
#   would actually be deployed) and CPU (so there is a like-for-like column).
#
# The honest comparison is therefore Colorist-on-CPU against the baselines on
# GPU: a CPU-only statistical operation against GPU-accelerated networks. That
# Colorist still wins is the claim, and it is stronger stated this way than by
# inventing a GPU number for it.
#
# ON IMAGE SIZE: each baseline declares its own native input resolution and the
# harness honours it (see reference_methods/inference_reporting.py, native_size).
# Forcing them all to a common 224 would run them off the resolution they were
# built for and make the timings meaningless.
#
#   THE RESOLUTIONS ARE NOT COMMON, so do not write "the size the baselines
#   default to" as if they agreed. As measured: 256 for adain, artflow, efdm,
#   iecontrast, mast, sanet, styleformer and stytr2; 224 for contrimix, sgvits
#   and stylizing_vit; 512 for modflows and wct2.
#
#   This matters for the energy column, not just for pedantry: modflows and wct2
#   are the two largest energy ratios against Colorist AND the two 512 rows, so
#   four times the pixel count is folded into the headline factor. The table
#   prints native_size per row so the comparison can be read per resolution.
#
# Colorist is measured at 256, the most common baseline resolution, and every run
# records its own native_size in the output so the table can state it per method.
#
# Usage:
#   export COLORIST_RESULTS=/data/local/colorist/results_camera_ready
#   bash scripts/inference_reporting/supplement_j_runtime.sh              # all
#   COLORIST_ONLY=1 bash scripts/inference_reporting/supplement_j_runtime.sh
# ============================================================================

set -uo pipefail

# ============================================================================
# Configuration
# ============================================================================
DATASET="pathmnist"
IMAGE_SIZE="${IMAGE_SIZE:-256}"          # the baselines' default native size
# 1,000, not 10,000: the count is set by the DEVICE, and Colorist is CPU-only.
# The supplement caption states the split as 10,000 on GPU and 1,000 on CPU, so
# a 10,000-iteration Colorist row would have printed a number contradicting the
# text next to it. The default said 10,000 until 2026-09-06.
#
# It is cheap either way -- 1,000 iterations of per-channel arithmetic is about
# 2.5 s -- so this is a consistency decision, not a cost one. The count governs
# the precision of the estimate, not its expected value.
NUM_ITERATIONS="${NUM_ITERATIONS:-1000}"
SEED=265017005
NUM_WORKERS=4

DATA_PATH="/data/local/colorist/data"
OUTPUT_PATH="${COLORIST_RESULTS:-/data/local/colorist/results}"
DOCKER_IMAGE="${COLORIST_IMAGE:-colorist:production}"
PROJECT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

COLORIST_ONLY="${COLORIST_ONLY:-0}"

# ============================================================================
# Preflight
# ============================================================================
echo "========================================================================"
echo "Supplement J: runtime and throughput"
echo "========================================================================"
echo "  Dataset:     $DATASET"
echo "  Image size:  ${IMAGE_SIZE}x${IMAGE_SIZE}"
echo "  Iterations:  $NUM_ITERATIONS"
echo "  Output:      $OUTPUT_PATH"
echo ""

if ! docker image inspect "$DOCKER_IMAGE" &> /dev/null; then
    echo "✗ Docker image '$DOCKER_IMAGE' not found." >&2
    exit 1
fi

case "$OUTPUT_PATH" in
    */results) echo "✗ Refusing to write into the original results tree." >&2; exit 1 ;;
esac

mkdir -p "$OUTPUT_PATH"

# ============================================================================
# Colorist (CPU only, by nature)
# ============================================================================
echo "------------------------------------------------------------------------"
echo "Colorist: rgb / mean_std, CPU"
echo "------------------------------------------------------------------------"

# No --gpus: the transform is numpy, so a GPU would sit idle and its presence
# would only muddy the measurement.
docker run --rm \
    --shm-size=16gb \
    --ipc=host \
    --workdir /app \
    --user "$(id -u):$(id -g)" \
    -v "$DATA_PATH:/app/data:ro" \
    -v "$OUTPUT_PATH:/app/results" \
    -e PYTHONPATH=/app \
    -e CUDA_VISIBLE_DEVICES="" \
    "$DOCKER_IMAGE" \
    python experiments/inference_reporting.py \
        --color_space rgb \
        --color_transfer_method mean_std \
        --channels 0 1 2 \
        --dataset "$DATASET" \
        --data_path /app/data \
        --output_path /app/results \
        --input_size "$IMAGE_SIZE" \
        --num_iterations "$NUM_ITERATIONS" \
        --num_workers "$NUM_WORKERS" \
        --seed "$SEED"

COLORIST_STATUS=$?
if [ $COLORIST_STATUS -eq 0 ]; then
    echo "  ✓ Colorist (CPU) done"
else
    echo "  ✗ Colorist (CPU) failed with $COLORIST_STATUS" >&2
fi

if [ "$COLORIST_ONLY" != "0" ]; then
    echo ""
    echo "COLORIST_ONLY set; skipping the baselines."
    exit $COLORIST_STATUS
fi

# ============================================================================
# Baselines (CPU and GPU)
# ============================================================================
# Delegated to reference_methods.sh, which already resolves per-method weights,
# native sizes and the CPU/GPU split. Overriding its iteration counts here
# keeps both halves of the table on the same protocol.
echo ""
echo "------------------------------------------------------------------------"
echo "Baselines: CPU and GPU, via reference_methods.sh"
echo "------------------------------------------------------------------------"
echo ""
echo "  COLORIST_RESULTS=$OUTPUT_PATH \\"
echo "      bash scripts/inference_reporting/reference_methods.sh"
echo ""
echo "That runs 10,000 GPU iterations (~1.4 h) and 1,000 CPU iterations (~13.4 h)."
echo "The CPU count is lower on purpose: at 10,000 it would be ~134 h, 92% of"
echo "which is three methods (styleformer 21.2 s/iter, modflows 14.4, wct2 8.7)."
echo "These are MEASURED totals from results_camera_ready. They read ~6 h, ~59 h"
echo "and 18.5 s/iter until 2026-09-07: projections the completed run did not"
echo "bear out, and the same three numbers had reached the supplement text."
echo "The count sets the precision of the estimate, not its expected value, so"
echo "means and medians stay comparable across devices. Only the tail"
echo "percentiles are looser on CPU. Report n per column in the table caption."
echo ""
echo "Run it separately: it is long, and its per-method weight resolution is"
echo "better watched than backgrounded."

exit $COLORIST_STATUS
