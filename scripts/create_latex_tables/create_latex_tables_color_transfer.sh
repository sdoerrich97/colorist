#!/bin/bash
# ============================================================================
# Docker LaTeX Table Generation Script
# ============================================================================
# Purpose: Generate LaTeX tables for color transfer results across all splits using Docker
# Usage: bash experiments/create_latex_tables_color_transfer_all_color_spaces.sh
# ============================================================================

# ============================================================================
# Docker Configuration
# ============================================================================
# Overridable, so tables can be built with the same image the results were
# computed with (see docker/Dockerfile.code-refresh).
DOCKER_IMAGE="${COLORIST_IMAGE:-colorist:production}"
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
# Host paths. All three must follow COLORIST_RESULTS: reading from a fresh tree
# while writing tables back into the original leaves the two indistinguishable,
# and a RESULTS_BASE pinned to the original would mount it into the container
# even when every other path points elsewhere.
if [ -z "${COLORIST_RESULTS:-}" ]; then
    echo "✗ COLORIST_RESULTS is not set." >&2
    echo "  Point it at the results tree to read from and write into, e.g." >&2
    echo "    export COLORIST_RESULTS=/data/local/colorist/results_camera_ready" >&2
    exit 1
fi
RESULTS_DIR="$COLORIST_RESULTS/color_transfer"
RESULTS_BASE="$COLORIST_RESULTS"
OUTPUT_DIR="$COLORIST_RESULTS/color_transfer/tables"

# Container paths
# Mount the entire results base so colorist dirs (color_space, color_space_advanced)
# are accessible alongside color_transfer
DOCKER_RESULTS_BASE="/app/results"
DOCKER_RESULTS_DIR="/app/results/color_transfer"
DOCKER_OUTPUT_DIR="/app/results/color_transfer/tables"

SCRIPT_PATH="experiments/create_latex_table_color_transfer.py"

# Splits to process
SPLITS=("train-train")

echo "====================================================================="
echo "Generating LaTeX Tables for Color Transfer Results (Docker)"
echo "====================================================================="
echo "Docker Image: $DOCKER_IMAGE"
echo "Results Directory (host): $RESULTS_DIR"
echo "Output Directory (host): $OUTPUT_DIR"
echo "Script Path: $SCRIPT_PATH"
echo "Splits: ${SPLITS[@]}"
echo "====================================================================="

# ============================================================================
# Verify Directories Exist
# ============================================================================
echo ""
echo "Verifying directories..."

if [ ! -d "$RESULTS_DIR" ]; then
    echo "✗ Results directory not found: $RESULTS_DIR"
    exit 1
else
    echo "✓ Results directory exists: $RESULTS_DIR"
fi

if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Output directory not found, creating: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
fi

# ============================================================================
# Run Generation
# ============================================================================

for SPLIT in "${SPLITS[@]}"; do
    echo ""
    echo "---------------------------------------------------------------------"
    echo "Processing Split: $SPLIT"
    echo "---------------------------------------------------------------------"
    
    # Run in Docker
    # We mount RESULTS_DIR to /app/results, so tables written to /app/results/tables 
    # will appear in OUTPUT_DIR on the host
    
    docker run --rm \
        --shm-size=16gb \
        --ipc=host \
        --workdir /app \
        --user "$(id -u):$(id -g)" \
        -v "$RESULTS_BASE:$DOCKER_RESULTS_BASE" \
        -e PYTHONPATH=/app \
        "$DOCKER_IMAGE" \
        python "$SCRIPT_PATH" \
            --results_dir "$DOCKER_RESULTS_DIR" \
            --output_dir "$DOCKER_OUTPUT_DIR" \
            --split "$SPLIT"
        
    if [ $? -eq 0 ]; then
        echo "✓ Tables generated for $SPLIT"
    else
        echo "✗ Failed to generate tables for $SPLIT"
        exit 1
    fi
done

echo ""
echo "====================================================================="
echo "✓ All tables generated successfully!"
echo "====================================================================="
echo "Output: $OUTPUT_DIR"
