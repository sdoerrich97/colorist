#!/bin/bash
# ============================================================================
# Docker Inference Speed Evaluation Script - Colorist Methods
# ============================================================================
# Evaluates inference time for colorist's color transfer methods across all
# combinations of:
# - Color spaces: rgb, lab, hsv, hsi, hsd, hed, lch, luv, yuv, ycbcr, yiq, ypbpr, ydbdr
# - Color transfer methods: mean_std, histogram, ehm
# - Strategies: direct, wavelet, regional, wavelet_regional
# - Wavelet types: dwt, swt
# - Wavelets: haar, db2, db4, sym2, coif1
# - Wavelet levels: 1, 2, 3
# - K-methods: silhouette, elbow, variance, dbscan, gmm_bic, entropy_gap
# - Matching methods: hungarian, greedy, jonker_volgenant, sinkhorn
# ============================================================================

set -e  # Exit on error

# ============================================================================
# Docker Configuration
# ============================================================================
DOCKER_IMAGE="${COLORIST_IMAGE:-colorist:production}"
PROJECT_PATH="/home/staff/sdoerric/research/colorist"

# Check if Docker image exists
if ! docker image inspect "$DOCKER_IMAGE" &> /dev/null; then
    echo "✗ Docker image '$DOCKER_IMAGE' not found!"
    exit 1
fi

echo "✓ Docker image '$DOCKER_IMAGE' found"

# ============================================================================
# Evaluation Configuration
# ============================================================================
DATASET="pathmnist"
NUM_ITERATIONS=1000
NUM_WORKERS=4
INPUT_SIZE=256

# Paths (local development - host machine)
DATA_PATH="/data/local/colorist/data"
OUTPUT_PATH="${COLORIST_RESULTS:-/data/local/colorist/results}"
HF_MODELS_CACHE="/data/local/model_cache/hf"
TORCH_MODELS_CACHE="/data/local/model_cache/torch"

# GPU configuration
GPU_DEVICES="${CUDA_VISIBLE_DEVICES:-all}"

# ============================================================================
# Parameter Definitions
# ============================================================================

# Color spaces to evaluate
COLOR_SPACES=(
    "rgb"
    "lab"
    "hsv"
    "hsi"
    "hsd"
    "hed"
    "lch"
    "luv"
    "yuv"
    "ycbcr"
    "yiq"
    "ypbpr"
    "ydbdr"
)

# Color transfer methods
COLOR_TRANSFER_METHODS=(
    "mean_std"
    "histogram"
    "ehm"
)

# Transfer strategies
STRATEGIES=(
    "direct"
    "wavelet"
    "regional"
    "wavelet_regional"
)

# Wavelet types (for wavelet and wavelet_regional strategies)
WAVELET_TYPES=(
    "dwt"
    "swt"
)

# Wavelet families (subset for tractable evaluation)
WAVELETS=(
    "haar"
    "db2"
    "db4"
    "sym2"
    "coif1"
)

# Wavelet decomposition levels
WAVELET_LEVELS=(
    1
    2
    3
)

# K-estimation methods (for regional and wavelet_regional strategies)
K_METHODS=(
    "silhouette"
    "elbow"
    "variance"
    "dbscan"
    "gmm_bic"
    "entropy_gap"
)

# Optimal transport matching methods
MATCHING_METHODS=(
    "hungarian"
    "greedy"
    "jonker_volgenant"
    "sinkhorn"
)

# ============================================================================
# Helper Functions
# ============================================================================

log_header() {
    echo ""
    echo "====================================================================="
    echo "$1"
    echo "====================================================================="
}

log_info() {
    echo "  ➤ $1"
}

log_success() {
    echo "  ✓ $1"
}

log_warning() {
    echo "  ⚠ $1"
}

log_error() {
    echo "  ✗ $1"
}

# Counter for tracking progress
TOTAL_CONFIGS=0
SUCCESSFUL_CONFIGS=0
FAILED_CONFIGS=0

# Function to run inference speed evaluation for a single configuration
evaluate_config() {
    local color_space=$1
    local method=$2
    local strategy=$3
    local wavelet_type=$4
    local wavelet=$5
    local wavelet_level=$6
    local k_method=$7
    local matching_method=$8
    
    TOTAL_CONFIGS=$((TOTAL_CONFIGS + 1))
    
    # Build config description
    local config_desc="${color_space}_${method}_${strategy}"
    if [ "$strategy" = "wavelet" ] || [ "$strategy" = "wavelet_regional" ]; then
        config_desc="${config_desc}_${wavelet_type}_${wavelet}_L${wavelet_level}"
    fi
    if [ "$strategy" = "regional" ] || [ "$strategy" = "wavelet_regional" ]; then
        config_desc="${config_desc}_${k_method}_${matching_method}"
    fi
    
    log_info "Evaluating: $config_desc"
    
    # Build command arguments
    CMD_ARGS=(
        --color_space "$color_space"
        --color_transfer_method "$method"
        --strategy "$strategy"
        --dataset "$DATASET"
        --data_path /app/data
        --output_path /app/results
        --input_size $INPUT_SIZE
        --num_iterations $NUM_ITERATIONS
        --num_workers $NUM_WORKERS
    )
    
    # Add wavelet parameters if needed
    if [ "$strategy" = "wavelet" ] || [ "$strategy" = "wavelet_regional" ]; then
        CMD_ARGS+=(
            --wavelet_type "$wavelet_type"
            --wavelet "$wavelet"
            --wavelet_level "$wavelet_level"
        )
    fi
    
    # Add regional parameters if needed
    if [ "$strategy" = "regional" ] || [ "$strategy" = "wavelet_regional" ]; then
        CMD_ARGS+=(
            --k_method "$k_method"
            --matching_method "$matching_method"
        )
    fi
    
    # Run Docker container
    docker run --rm \
        --gpus "$GPU_DEVICES" \
        --shm-size=16gb \
        --ipc=host \
        --workdir /app \
        --user "$(id -u):$(id -g)" \
        -v "$DATA_PATH:/app/data:ro" \
        -v "$OUTPUT_PATH:/app/results" \
        -v "$HF_MODELS_CACHE:/app/hf_models" \
        -v "$TORCH_MODELS_CACHE:/app/torch_models" \
        -e PYTHONPATH=/app \
        -e HF_HOME=/app/hf_models \
        -e TORCH_HOME=/app/torch_models \
        "$DOCKER_IMAGE" \
        python experiments/inference_reporting.py "${CMD_ARGS[@]}"
    
    if [ $? -eq 0 ]; then
        log_success "$config_desc completed"
        SUCCESSFUL_CONFIGS=$((SUCCESSFUL_CONFIGS + 1))
        return 0
    else
        log_error "$config_desc failed"
        FAILED_CONFIGS=$((FAILED_CONFIGS + 1))
        return 1
    fi
}

# ============================================================================
# Main Execution
# ============================================================================

log_header "Colorist Inference Speed Evaluation - All Configurations"
echo "Dataset: $DATASET"
echo "Iterations: $NUM_ITERATIONS"
echo "Image Size: $INPUT_SIZE"
echo "GPU: $GPU_DEVICES"
echo ""

START_TIME=$(date +%s)

# ============================================================================
# Category 1: Direct Strategy (Color Space × Transfer Method)
# ============================================================================
log_header "Category 1: Direct Strategy"
echo "Color Spaces: ${#COLOR_SPACES[@]}"
echo "Transfer Methods: ${#COLOR_TRANSFER_METHODS[@]}"
echo "Total configurations: $((${#COLOR_SPACES[@]} * ${#COLOR_TRANSFER_METHODS[@]}))"

for color_space in "${COLOR_SPACES[@]}"; do
    for method in "${COLOR_TRANSFER_METHODS[@]}"; do
        evaluate_config "$color_space" "$method" "direct" "" "" "" "" "" || true
    done
done

# ============================================================================
# Category 2: Wavelet Strategy (Color Space × Transfer Method × Wavelet Config)
# ============================================================================
log_header "Category 2: Wavelet Strategy"
WAVELET_CONFIGS=$((${#COLOR_SPACES[@]} * ${#COLOR_TRANSFER_METHODS[@]} * ${#WAVELET_TYPES[@]} * ${#WAVELETS[@]} * ${#WAVELET_LEVELS[@]}))
echo "Total configurations: $WAVELET_CONFIGS"

for color_space in "${COLOR_SPACES[@]}"; do
    for method in "${COLOR_TRANSFER_METHODS[@]}"; do
        for wavelet_type in "${WAVELET_TYPES[@]}"; do
            for wavelet in "${WAVELETS[@]}"; do
                for wavelet_level in "${WAVELET_LEVELS[@]}"; do
                    evaluate_config "$color_space" "$method" "wavelet" \
                        "$wavelet_type" "$wavelet" "$wavelet_level" "" "" || true
                done
            done
        done
    done
done

# ============================================================================
# Category 3: Regional Strategy (Color Space × Transfer Method × Regional Config)
# ============================================================================
log_header "Category 3: Regional Strategy"
REGIONAL_CONFIGS=$((${#COLOR_SPACES[@]} * ${#COLOR_TRANSFER_METHODS[@]} * ${#K_METHODS[@]} * ${#MATCHING_METHODS[@]}))
echo "Total configurations: $REGIONAL_CONFIGS"

for color_space in "${COLOR_SPACES[@]}"; do
    for method in "${COLOR_TRANSFER_METHODS[@]}"; do
        for k_method in "${K_METHODS[@]}"; do
            for matching_method in "${MATCHING_METHODS[@]}"; do
                evaluate_config "$color_space" "$method" "regional" \
                    "" "" "" "$k_method" "$matching_method" || true
            done
        done
    done
done

# ============================================================================
# Category 4: Wavelet + Regional Strategy (All combinations)
# ============================================================================
log_header "Category 4: Wavelet + Regional Strategy"
COMBINED_CONFIGS=$((${#COLOR_SPACES[@]} * ${#COLOR_TRANSFER_METHODS[@]} * ${#WAVELET_TYPES[@]} * ${#WAVELETS[@]} * ${#WAVELET_LEVELS[@]} * ${#K_METHODS[@]} * ${#MATCHING_METHODS[@]}))
echo "Total configurations: $COMBINED_CONFIGS"
echo "⚠ This will take a significant amount of time..."

for color_space in "${COLOR_SPACES[@]}"; do
    for method in "${COLOR_TRANSFER_METHODS[@]}"; do
        for wavelet_type in "${WAVELET_TYPES[@]}"; do
            for wavelet in "${WAVELETS[@]}"; do
                for wavelet_level in "${WAVELET_LEVELS[@]}"; do
                    for k_method in "${K_METHODS[@]}"; do
                        for matching_method in "${MATCHING_METHODS[@]}"; do
                            evaluate_config "$color_space" "$method" "wavelet_regional" \
                                "$wavelet_type" "$wavelet" "$wavelet_level" \
                                "$k_method" "$matching_method" || true
                        done
                    done
                done
            done
        done
    done
done

# ============================================================================
# Summary Report
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

log_header "Evaluation Summary"

echo ""
echo "Total configurations evaluated: $TOTAL_CONFIGS"
echo "  ✓ Successful: $SUCCESSFUL_CONFIGS"
echo "  ✗ Failed: $FAILED_CONFIGS"
echo ""
echo "Total time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""
echo "Results saved to: $OUTPUT_PATH/inference_reporting/$DATASET/metrics.json"
echo ""

log_header "Done"
