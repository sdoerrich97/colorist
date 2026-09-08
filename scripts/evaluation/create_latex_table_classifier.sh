#!/bin/bash
# ============================================================================
# Create LaTeX Tables for Classifier Evaluation
# ============================================================================
#
# Generates LaTeX tables from the metrics.json produced by
# classifier_evaluation.py / classifier_evaluation.sh.
#
# Tables generated:
# - Per-dataset: mean +/- std over seeds for each metric and split
# - Aggregate: averaged across dataset groups (MedMNIST all, colored,
#   grayscale, selected, other, histopathology, dermatology)
#
# Usage: bash scripts/evaluation/create_latex_table_classifier.sh
# ============================================================================

# ============================================================================
# Docker Configuration
# ============================================================================
DOCKER_IMAGE="colorist:production"
PROJECT_PATH="/home/staff/sdoerric/research/colorist"

# Check if Docker image exists
if ! docker image inspect "$DOCKER_IMAGE" &> /dev/null; then
    echo "✗ Docker image '$DOCKER_IMAGE' not found!"
    echo "Please build the image first:"
    echo "  cd $PROJECT_PATH"
    echo "  docker build --target production -t colorist:production ."
    exit 1
fi

echo "✓ Docker image '$DOCKER_IMAGE' found"

# ============================================================================
# Configuration
# ============================================================================
RESULTS_PATH="${COLORIST_RESULTS:-/data/local/colorist/results}"
METRICS_FILE="${RESULTS_PATH}/classifier_evaluation/metrics.json"
OUTPUT_DIR="${RESULTS_PATH}/classifier_evaluation/tables"

CLASSIFIER="densenet121"
PRECISION=2

echo "====================================================================="
echo "Generating LaTeX Tables for Color Transfer Results (Docker)"
echo "====================================================================="
echo "Docker Image: $DOCKER_IMAGE"
echo "Metrics file: $METRICS_FILE"
echo "Output directory: $OUTPUT_DIR"
echo "Classifier: $CLASSIFIER"
echo "Precision: $PRECISION"
echo "====================================================================="

# ============================================================================
# Verify Directories Exist
# ============================================================================
echo ""
echo "Verifying directories..."
if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Output directory not found, creating: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
fi

# ============================================================================
# Run Generation
# ============================================================================
# Check metrics file exists
if [ ! -f "$METRICS_FILE" ]; then
    echo "Error: Metrics file not found: $METRICS_FILE"
    exit 1
fi

docker run --rm \
    --shm-size=16gb \
    --ipc=host \
    --workdir /app \
    --user "$(id -u):$(id -g)" \
    -v "$RESULTS_PATH:/app/results" \
    -e PYTHONPATH=/app \
    "$DOCKER_IMAGE" \
    python experiments/create_latex_table_classifier.py \
        --metrics_file /app/results/classifier_evaluation/metrics.json \
        --output_dir /app/results/classifier_evaluation/tables \
        --classifier "$CLASSIFIER" \
        --precision $PRECISION

echo ""
echo "Done! Tables saved to: $OUTPUT_DIR"
