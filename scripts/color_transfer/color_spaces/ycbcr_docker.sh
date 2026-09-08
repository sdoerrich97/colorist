#!/bin/bash
# ============================================================================
# Docker Evaluation Script - YCBCR Color Space Transfer on Multiple Datasets
# ============================================================================
# Purpose: Evaluate YCBCR color space transfer on multiple datasets using Docker
# Usage: bash scripts/color_transfer/color_spaces/ycbcr_docker.sh
# ============================================================================

# ============================================================================
# Docker Configuration
# ============================================================================
# Overridable so a code-refreshed image (docker/Dockerfile.code-refresh) can be
# used without editing 26 drivers.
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
# Evaluation Configuration
# ============================================================================
COLOR_SPACE="ycbcr"

# Datasets to evaluate
DATASETS=(
    "epistr"
    "camelyon17wilds"
    "fitzpatrick17k"
    "ddi"
    "bloodmnist"
    "breastmnist"
    "chestmnist"
    "dermamnist"
    "octmnist"
    "organamnist"
    "organcmnist"
    "organsmnist"
    "pathmnist"
    "pneumoniamnist"
    "retinamnist"
    "tissuemnist"
    "peripheral_blood"
    "bone_marrow_smears_and_peripheral_blood"
    "retina"
)

# Optional narrowing, e.g. COLORIST_DATASETS="pneumoniamnist organsmnist" to
# recompute one gap without walking the whole 19-dataset sweep.
if [ -n "${COLORIST_DATASETS:-}" ]; then
    read -r -a DATASETS <<< "$COLORIST_DATASETS"
fi

# Splits to evaluate
# Section D reports ArtFID on the training sets only (main manuscript
# Section 3.1), and create_latex_table_color_space.py reads one split per
# invocation with the driver passing train-train. Computing val and test
# tripled the sweep to feed tables nothing reads.
# SPLITS=("train" "val" "test")
SPLITS=("train")

# Evaluation parameters
SEEDS=(71397589 133560673 265017005)
NUM_IMAGES_SOURCE=800
NUM_IMAGES_REFERENCE=800
INPUT_SIZE=256
NUM_WORKERS=1
TRANSFER_METHODS=("mean_std" "histogram" "ehm")

# Edge and depth detection methods
EDGE_METHODS=("ldc")
DEPTH_METHODS=("depthanything_v2_large")

# Paths (local development - host machine)
DATA_PATH="/data/local/colorist/data"
# Results root. Deliberately has no default: metrics.json is merged rather than
# overwritten, so a run that silently lands in the original tree interleaves two
# eras in one file with nothing marking the boundary. Naming the destination is
# cheap; recovering a contaminated baseline is not.
if [ -z "${COLORIST_RESULTS:-}" ]; then
    echo "✗ COLORIST_RESULTS is not set." >&2
    echo "  Point it at the results tree to write into, e.g." >&2
    echo "    export COLORIST_RESULTS=/data/local/colorist/results_camera_ready" >&2
    echo "  Use /data/local/colorist/results only to rebuild the original tree." >&2
    exit 1
fi
OUTPUT_PATH="$COLORIST_RESULTS/color_space"
EDGE_MODELS_DIR="/data/local/model_cache/others/edge_models"
HF_MODELS_CACHE="/data/local/model_cache/hf"
TORCH_MODELS_CACHE="/data/local/model_cache/torch"

# GPU configuration
GPU_DEVICES="${CUDA_VISIBLE_DEVICES:-all}"

echo "====================================================================="
echo "Docker YCBCR Color Space Transfer Evaluation on Multiple Datasets"
echo "====================================================================="
echo "Docker Image: $DOCKER_IMAGE"
echo "Color Space: $COLOR_SPACE"
echo "Datasets: ${DATASETS[@]}"
echo "Splits: ${SPLITS[@]}"
echo "Data Path (host): $DATA_PATH"
echo "Output Path (host): $OUTPUT_PATH"
echo "Edge Models Dir (host): $EDGE_MODELS_DIR"
echo "Huggingface Models Cache (host): $HF_MODELS_CACHE"
echo "Torch Models Cache (host): $TORCH_MODELS_CACHE"
echo "Seeds: ${SEEDS[@]}"
echo "Num Images Source: $NUM_IMAGES_SOURCE"
echo "Num Images Reference: $NUM_IMAGES_REFERENCE"
echo "Image Size: $INPUT_SIZE"
echo "Transfer Methods: ${TRANSFER_METHODS[@]}"
echo "Edge Methods: ${EDGE_METHODS[@]}"
echo "Depth Methods: ${DEPTH_METHODS[@]}"
echo "GPU Devices: $GPU_DEVICES"
echo "====================================================================="

# ============================================================================
# Verify Directories Exist
# ============================================================================
echo ""
echo "Verifying directories..."

for dir in "$DATA_PATH" "$OUTPUT_PATH" "$EDGE_MODELS_DIR" "$HF_MODELS_CACHE" "$TORCH_MODELS_CACHE"; do
    if [ ! -d "$dir" ]; then
        echo "✗ Directory not found: $dir"
        echo "Creating directory..."
        mkdir -p "$dir"
        echo "✓ Directory created: $dir"
    else
        echo "✓ Directory exists: $dir"
    fi
done

# ============================================================================
# Run Evaluation
# ============================================================================
echo ""
echo "====================================================================="
echo "Running Evaluation"
echo "====================================================================="

# Run evaluation for each dataset
FAILED_INVOCATIONS=()
SKIPPED_INVOCATIONS=0

for DATASET in "${DATASETS[@]}"; do
    echo ""
    echo "========================================================================"
    echo "Processing Dataset: $DATASET"
    echo "========================================================================"
    
    DATASET_SOURCE="$DATASET"
    DATASET_REFERENCE="$DATASET"
    
    # Run evaluation for each split
    for SPLIT in "${SPLITS[@]}"; do
        echo ""
        echo "--------------------------------------------------------------------"
        echo "Dataset: $DATASET | Split: $SPLIT"
        echo "--------------------------------------------------------------------"
        
        SPLIT_SOURCE="$SPLIT"
        SPLIT_REFERENCE="$SPLIT"
        
        # Run evaluation for each transfer method
        for TRANSFER_METHOD in "${TRANSFER_METHODS[@]}"; do
            echo ""
            echo "  Transfer Method: $TRANSFER_METHOD"
            
            # Run evaluation for each seed
            for SEED in "${SEEDS[@]}"; do
                echo ""
                echo "    Dataset: $DATASET | Split: $SPLIT | Method: $TRANSFER_METHOD | Seed: $SEED"
                
                # Optional second results tree the resume guard also counts as coverage, so a
                # sweep can write into a fresh tree while skipping what an older one holds.
                # The two trees were shown to agree to <0.3% relative; see the README.
                MERGE_ARGS=()
                if [ -n "${COLORIST_RESULTS_MERGE:-}" ]; then
                    MERGE_ARGS=(--also "$COLORIST_RESULTS_MERGE/$(basename "$OUTPUT_PATH")/${DATASET_SOURCE}-${DATASET_REFERENCE}_pairwise/metrics.json")
                fi

                # Resume guard. metrics.json merges, so this script is safe to
                # re-run after a crash -- but without this check a re-run recomputes
                # every finished invocation from the top. Set COLORIST_FORCE=1 to
                # recompute regardless.
                METRICS_FILE="$OUTPUT_PATH/${DATASET_SOURCE}-${DATASET_REFERENCE}_pairwise/metrics.json"
                if [ "${COLORIST_FORCE:-0}" != "1" ] && python3 "$PROJECT_PATH/scripts/color_transfer/_completed.py" \
                        --metrics "$METRICS_FILE" \
                        --split "$SPLIT_SOURCE-$SPLIT_REFERENCE" \
                        --keys "$COLOR_SPACE" "$TRANSFER_METHOD" \
                        --seed "$SEED" "${MERGE_ARGS[@]}"; then
                    echo "    ~ already recorded, skipping"
                    SKIPPED_INVOCATIONS=$((SKIPPED_INVOCATIONS + 1))
                    continue
                fi

                docker run --rm \
                    --gpus "$GPU_DEVICES" \
                    --shm-size=16gb \
                    --ipc=host \
                    --workdir /app \
                    --user "$(id -u):$(id -g)" \
                    -v "$DATA_PATH:/app/data:ro" \
                    -v "$OUTPUT_PATH:/app/results" \
                    -v "$EDGE_MODELS_DIR:/app/edge_models:ro" \
                    -v "$HF_MODELS_CACHE:/app/hf_models" \
                    -v "$TORCH_MODELS_CACHE:/app/torch_models" \
                    -e PYTHONPATH=/app \
                    -e HF_HOME=/app/hf_models \
                    -e TORCH_HOME=/app/torch_models \
                    "$DOCKER_IMAGE" \
                    python experiments/color_transfer.py \
                        --color_space "$COLOR_SPACE" \
                        --dataset_source "$DATASET_SOURCE" \
                        --dataset_reference "$DATASET_REFERENCE" \
                        --dataset_split_source "$SPLIT_SOURCE" \
                        --dataset_split_reference "$SPLIT_REFERENCE" \
                        --data_path /app/data \
                        --output_path /app/results \
                        --seed $SEED \
                        --num_images_source $NUM_IMAGES_SOURCE \
                        --num_images_reference $NUM_IMAGES_REFERENCE \
                        --input_size $INPUT_SIZE \
                        --num_workers $NUM_WORKERS \
                        --color_transfer_method $TRANSFER_METHOD \
                        --edge_methods ${EDGE_METHODS[@]} \
                        --depth_methods ${DEPTH_METHODS[@]} \
                        --edge_models_dir /app/edge_models
                
                # Check exit status
                #
                # A failed invocation costs itself, not the rest of the color
                # space. This used to `exit 1`, so one transient failure on
                # fitzpatrick17k/histogram aborted HED after 22 of 171
                # invocations, the dispatcher moved on to the next space, and
                # the run still printed "All done." Losing 149 invocations
                # (~31 GPU-hours) to one bad image is not a reasonable trade
                # over a multi-day sweep; metrics.json merges, so the space can
                # be topped up afterwards.
                if [ $? -eq 0 ]; then
                    echo "    ✓ Evaluation completed successfully!"
                else
                    echo "    ✗ Evaluation failed!"
                    FAILED_INVOCATIONS+=("$COLOR_SPACE/$DATASET/$TRANSFER_METHOD/seed$SEED")
                fi
            done
            
            echo ""
            echo "  ✓ Completed all seeds for transfer method $TRANSFER_METHOD"
        done
        
        echo ""
        echo "✓ Completed all seeds for dataset $DATASET, split $SPLIT"
    done
    
    echo ""
    echo "✓ Completed all evaluations for dataset: $DATASET"
done

echo ""
echo "========================================================================"
echo "✓ All evaluations completed successfully!"
echo "========================================================================"
echo "Results: $OUTPUT_PATH"
echo "Skipped (already recorded): $SKIPPED_INVOCATIONS"

# ============================================================================
# Failure report
# ============================================================================
if [ ${#FAILED_INVOCATIONS[@]} -gt 0 ]; then
    echo ""
    echo "====================================================================="
    echo "✗ ${#FAILED_INVOCATIONS[@]} invocation(s) failed in $COLOR_SPACE:"
    printf '    %s\n' "${FAILED_INVOCATIONS[@]}"
    echo "Re-run this script to fill them; metrics.json merges."
    echo "====================================================================="
    exit 1
fi
