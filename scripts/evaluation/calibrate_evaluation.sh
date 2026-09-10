#!/bin/bash
# ============================================================================
# Calibration run for the camera-ready re-evaluation
# ============================================================================
# Runs ONE classifier evaluation and checks it against the published value
# before the full sweep is launched.
#
# Why this exists: the supplement is being rebuilt from scratch rather than
# from the stored result files. Before ~1000 evaluations run, confirm that
#   (a) the pipeline still reproduces a number the paper reports, and
#   (b) how long a single evaluation takes, so the sweep can be sized from a
#       measurement instead of a guess.
#
# Target cell: pathmnist / color_transfer-rgb-direct-mean_std-30percent /
# seed 265017005, test split. Published balanced accuracy 0.9198707488144543
# (from /data/local/colorist/results/classifier_evaluation/metrics.json).
#
# Writes to a FRESH output tree so the existing 1.2 TB of results is untouched.
#
# Usage: bash scripts/evaluation/calibrate_evaluation.sh
# ============================================================================

set -uo pipefail

# ============================================================================
# Configuration
# ============================================================================
DATA_PATH="/data/local/colorist/data"
OUTPUT_PATH="/data/local/colorist/results_camera_ready"
MODELS_PATH="/data/local/colorist/models/training"

DOCKER_IMAGE="colorist:production"
GPU_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

DATASET="pathmnist"
CLASSIFIER="densenet121"
METHOD="color_transfer-rgb-direct-mean_std-30percent"
SEED=265017005
INPUT_SIZE=224
BATCH_SIZE=256
NUM_WORKERS=4

WEIGHTS_NAME="${DATASET}-${CLASSIFIER}-${METHOD}-seed${SEED}.pth"
EXPECTED_BAL_ACC=0.9198707488144543
TOLERANCE=1e-6

# ============================================================================
# Preflight
# ============================================================================
echo "========================================================================"
echo "Calibration run"
echo "========================================================================"

if ! docker image inspect "$DOCKER_IMAGE" &> /dev/null; then
    echo "✗ Docker image '$DOCKER_IMAGE' not found." >&2
    exit 1
fi

if [ ! -f "${MODELS_PATH}/${WEIGHTS_NAME}" ]; then
    echo "✗ Checkpoint not found: ${MODELS_PATH}/${WEIGHTS_NAME}" >&2
    exit 1
fi

# The whole point of the re-run is not to touch the old results tree.
case "$OUTPUT_PATH" in
    */results) echo "✗ OUTPUT_PATH must not be the original results tree." >&2; exit 1 ;;
esac

mkdir -p "$OUTPUT_PATH"

echo "  Dataset:   $DATASET"
echo "  Method:    $METHOD"
echo "  Seed:      $SEED"
echo "  Weights:   $WEIGHTS_NAME"
echo "  Output:    $OUTPUT_PATH"
echo "  Expecting: balanced_accuracy = $EXPECTED_BAL_ACC"
echo ""

# ============================================================================
# Run
# ============================================================================
START=$(date +%s)

docker run --rm \
    --gpus "device=$GPU_DEVICES" \
    --shm-size=16gb \
    --ipc=host \
    --workdir /app \
    --user "$(id -u):$(id -g)" \
    -v "$DATA_PATH:/app/data:ro" \
    -v "$OUTPUT_PATH:/app/results" \
    -v "$MODELS_PATH:/app/models:ro" \
    -e PYTHONPATH=/app \
    -e CUDA_VISIBLE_DEVICES=0 \
    "$DOCKER_IMAGE" \
    python experiments/classifier_evaluation.py \
        --dataset "$DATASET" \
        --data_path /app/data \
        --classifier "$CLASSIFIER" \
        --method "$METHOD" \
        --seed "$SEED" \
        --weights_path "/app/models/${WEIGHTS_NAME}" \
        --output_path /app/results \
        --input_size "$INPUT_SIZE" \
        --batch_size "$BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        --splits "train" "val" "test"

STATUS=$?
ELAPSED=$(( $(date +%s) - START ))

echo ""
echo "========================================================================"
echo "Exit code: $STATUS    Wall clock: ${ELAPSED}s"

if [ $STATUS -ne 0 ]; then
    echo "✗ Evaluation failed; do not launch the sweep." >&2
    exit $STATUS
fi

# ============================================================================
# Verify against the published value
# ============================================================================
python3 - "$OUTPUT_PATH" "$DATASET" "$CLASSIFIER" "$METHOD" "$SEED" \
          "$EXPECTED_BAL_ACC" "$TOLERANCE" <<'PY'
import json
import sys
from pathlib import Path

out, dataset, classifier, method, seed, expected, tol = sys.argv[1:8]
expected, tol = float(expected), float(tol)

path = Path(out) / "classifier_evaluation" / "metrics.json"
if not path.is_file():
    sys.exit(f"metrics.json not written to {path}")

try:
    got = json.loads(path.read_text())["metrics"][dataset][classifier][method][seed]["test"][
        "balanced_accuracy"
    ]
except KeyError as exc:
    sys.exit(f"no entry for {dataset}/{classifier}/{method}/{seed}: missing key {exc}")

delta = abs(got - expected)
print(f"  published: {expected!r}")
print(f"  produced:  {got!r}")
print(f"  delta:     {delta:.3e}")

if delta <= tol:
    print("\n  PASS: the pipeline reproduces the published cell. Sweep is safe to launch.")
else:
    sys.exit(
        "\n  FAIL: the produced value does not match the published one. "
        "Do not launch the sweep; investigate first."
    )
PY

VERIFY=$?
echo "========================================================================"

if [ $VERIFY -eq 0 ]; then
    echo ""
    echo "Sizing: one evaluation of ${DATASET} (train+val+test) took ${ELAPSED}s."
    echo "The Colorist sweep is ~1000 evaluations across 19 datasets of varying size,"
    echo "so use this only as an order-of-magnitude anchor."
fi

exit $VERIFY
