#!/bin/bash
# ============================================================================
# Docker Inference Evaluation Script
# ============================================================================
# Evaluates inference time and compute requirements for all reference 
# color/style transfer methods.
#
# Categories:
# - Training-required style transfer: adain, adaattn, aespanet, artflow, 
#   cast, efdm, iecontrast, mast, sanet, styleformer, stytr2
# - Training-free style transfer: diffstyle, diffuseit, instantstyle, 
#   styleid, stylessp
# - Photorealistic color transfer: photonas, deeppreset, modflows, wct2
# - Medical color transfer: contrimix, sgvits, stylizing_vit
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
NUM_WORKERS=4

# Iteration counts for supplement section J. Overridable from the environment.
#
# The two devices deliberately run different counts, priced from the previous
# run's measured latencies over the thirteen Table 2 methods:
#
#   GPU  10,000 iterations  ~1.4 h total. Cheap, so take the tighter estimate.
#   CPU   1,000 iterations  ~6 h total. At 10,000 it would be ~59 h and rising,
#                           87% of it styleformer alone at 18.5 s/iteration,
#                           with modflows, stytr2 and wct2 having no CPU
#                           baseline yet.
#
# Differing counts do not bias the comparison: the iteration count sets the
# precision of the latency estimate, not its expected value, so the mean and
# median columns stay directly comparable. Only the tail percentiles (p95, p99)
# are looser on the CPU side, and the supplement caption should say so and
# report n per column.
GPU_NUM_ITERATIONS="${GPU_NUM_ITERATIONS:-10000}"
GPU_NUM_WARMUP="${GPU_NUM_WARMUP:-50}"

CPU_NUM_ITERATIONS="${CPU_NUM_ITERATIONS:-1000}"
# Was 1 while the CPU pass ran only 50 iterations. Raised to match the GPU
# warmup so both devices are measured the same way; against 1,000 timed
# iterations the extra warmup is negligible.
CPU_NUM_WARMUP="${CPU_NUM_WARMUP:-50}"

# Paths (local development - host machine)
DATA_PATH="/data/local/colorist/data"
OUTPUT_PATH="${COLORIST_RESULTS:-/data/local/colorist/results}"
MODELS_DIR="/data/local/colorist/models/pretraining"
PRETRAINED_MODELS_DIR="/data/local/colorist/models/pretrained"
OTHER_MODELS_CACHE="/data/local/model_cache/others"
HF_MODELS_CACHE="/data/local/model_cache/hf"
TORCH_MODELS_CACHE="/data/local/model_cache/torch"

# GPU configuration
GPU_DEVICES="${CUDA_VISIBLE_DEVICES:-all}"

# ============================================================================
# Method Definitions
# ============================================================================

# Training-required style transfer methods (need pretrained weights)
TRAINING_REQUIRED_METHODS=(
    "adain"
    # "adaattn"
    # # "aespanet"
    "artflow"
    # # "cast"
    "efdm"
    "iecontrast"
    "mast"
    "sanet"
    "styleformer"
    "stytr2"
)

# Training-free style transfer methods (use pretrained diffusion models)
# TRAINING_FREE_METHODS=(
#     "styleid"
#     "diffuseit"
#     "instantstyle"
#     "diffstyle"
#     "stylessp"
# )

# Photorealistic color transfer methods
PHOTOREALISTIC_METHODS=(
    # "photonas"
    # "deeppreset"
    "modflows"
    "wct2"
)

# Medical color transfer methods
MEDICAL_METHODS=(
    "contrimix"
    "sgvits"
    "stylizing_vit"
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

# Function to check if weights exist for a method
get_weights_path() {
    local method=$1
    local weights_name="${DATASET}-${DATASET}_${method}.pth"
    local weights_path=""
    
    # Photorealistic methods use pretrained directory with specific naming
    if [ "$method" == "photonas" ]; then
        weights_path="${PRETRAINED_MODELS_DIR}/photonas.pth.tar"
    
    elif [ "$method" == "deeppreset" ]; then
        weights_path="${PRETRAINED_MODELS_DIR}/deeppreset.pth.tar"
    
    elif [ "$method" == "modflows" ]; then
        weights_path="${PRETRAINED_MODELS_DIR}/modflows.pt"

    elif [ "$method" == "wct2" ]; then
        weights_path="${PRETRAINED_MODELS_DIR}/wct2.pt"
    
    # Training-free diffusion methods with pretrained weights
    elif [ "$method" == "diffuseit" ]; then
        weights_path="${PRETRAINED_MODELS_DIR}/diffuseit.pt"
    
    elif [ "$method" == "diffstyle" ]; then
        weights_path="${PRETRAINED_MODELS_DIR}/diffstyle.pt"
    
    # StyleSSP uses IP-Adapter (special case)
    elif [ "$method" == "stylessp" ]; then
        weights_path="${OTHER_MODELS_CACHE}/IP-Adapter"
    
    # styleid and instantstyle don't need weights (use HuggingFace cached models)
    elif [ "$method" == "styleid" ] || [ "$method" == "instantstyle" ]; then
        echo "none"
        return 0
    
    else
        weights_path="$MODELS_DIR/$weights_name"
    fi
    
    if [ -f "$weights_path" ] || [ -d "$weights_path" ]; then
        echo "$weights_path"
    else
        echo ""
    fi
}

# Function to run inference evaluation for a single method
evaluate_method() {
    local method=$1
    local requires_weights=$2
    local device=$3           # 'cuda' or 'cpu'
    local num_iterations=$4   # Number of timed iterations
    local num_warmup=$5       # Number of warmup iterations
    
    local device_label="GPU"
    if [ "$device" = "cpu" ]; then
        device_label="CPU"
    fi
    
    log_info "Evaluating: $method ($device_label, $num_iterations iters, $num_warmup warmup)"
    
    # Determine weights arguments
    WEIGHTS_ARG=""
    MOUNT_WEIGHTS=""
    EXTRA_MOUNTS=""
    EXTRA_ENV=""
    
    # Check weight requirements based on method type
    local weights_path=$(get_weights_path "$method")
    
    # Methods that don't need weights (styleid, instantstyle)
    if [ "$weights_path" = "none" ]; then
        log_info "No weights required (uses HuggingFace cached models)"
    
    # StyleSSP special case - needs IP-Adapter
    elif [ "$method" = "stylessp" ]; then
        if [ -d "$weights_path" ]; then
            local ip_instruct_ckpt="${weights_path}/sdxl_models/ip-adapter-instruct-sdxl.bin"
            if [ -f "$ip_instruct_ckpt" ]; then
                log_info "Using IP-Adapter weights"
                WEIGHTS_ARG="--model_weights /app/other_models/IP-Adapter,/app/other_models/IP-Adapter/sdxl_models/ip-adapter-instruct-sdxl.bin"
                EXTRA_MOUNTS="-v ${OTHER_MODELS_CACHE}:/app/other_models"
                EXTRA_ENV="-e IP_ADAPTER_PATH_DIR=/app/other_models/IP-Adapter -e IP_INSTRUCT_CKPT=/app/other_models/IP-Adapter/sdxl_models/ip-adapter-instruct-sdxl.bin"
            else
                log_warning "IP-Adapter instruct checkpoint not found: $ip_instruct_ckpt"
                log_warning "Skipping $method..."
                return 1
            fi
        else
            log_warning "IP-Adapter not found at: $weights_path"
            log_warning "Skipping $method..."
            return 1
        fi
    
    # Methods that require weights
    elif [ "$requires_weights" = "true" ]; then
        if [ -n "$weights_path" ]; then
            local weights_name=$(basename "$weights_path")
            log_info "Using weights: $weights_name"
            WEIGHTS_ARG="--model_weights /app/models/$weights_name"
            MOUNT_WEIGHTS="-v $weights_path:/app/models/$weights_name:ro"
        else
            log_warning "Weights not found for $method"
            log_warning "Skipping $method..."
            return 1
        fi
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
        $MOUNT_WEIGHTS \
        $EXTRA_MOUNTS \
        -e PYTHONPATH=/app \
        -e HF_HOME=/app/hf_models \
        -e TORCH_HOME=/app/torch_models \
        $EXTRA_ENV \
        "$DOCKER_IMAGE" \
        python experiments/reference_methods/inference_reporting.py \
            --method "$method" \
            $WEIGHTS_ARG \
            --dataset "$DATASET" \
            --data_path /app/data \
            --output_path /app/results \
            --device "$device" \
            --num_iterations $num_iterations \
            --num_warmup $num_warmup \
            --num_workers $NUM_WORKERS
    
    if [ $? -eq 0 ]; then
        log_success "$method ($device_label) completed successfully"
        return 0
    else
        log_error "$method ($device_label) failed"
        return 1
    fi
}

# ============================================================================
# Main Execution
# ============================================================================

log_header "Inference Evaluation - All Reference Methods"
echo "Dataset: $DATASET"
echo "GPU Evaluation: $GPU_NUM_ITERATIONS iterations, $GPU_NUM_WARMUP warmup"
echo "CPU Evaluation: $CPU_NUM_ITERATIONS iterations, $CPU_NUM_WARMUP warmup"
echo "GPU: $GPU_DEVICES"
# Printed because a run that silently benchmarks only one device is exactly the
# failure this driver already produced once.
echo "Devices to benchmark: $COLORIST_DEVICES"
echo "Methods to benchmark: ${COLORIST_METHODS:-all}"
echo ""

# Track results
SUCCESSFUL_GPU=()
SUCCESSFUL_CPU=()
FAILED_METHODS=()
SKIPPED_METHODS=()

# Which devices to benchmark. The supplement's table reports baselines on GPU,
# so "cuda" is not optional for it; the CPU pass exists to give the caption a
# like-for-like column and to price the 10,000-iteration CPU claim.
#
# The GPU half was commented out in this function in every commit that has ever
# touched this file, while GPU_NUM_ITERATIONS sat above being tuned to 10,000 by
# two separate commits. So the config was live and the code path was dead, and a
# full overnight run on 2026-09-06 produced 12 CPU rows and no GPU row at all --
# the half the table does not use. Restored 2026-09-07.
#
# Set COLORIST_DEVICES to run only what is missing. metrics.json merges by
# <method>_<device> key, so a cuda-only pass fills the gap without spending the
# ~6 h the CPU pass costs again:
#
#   COLORIST_DEVICES=cuda bash scripts/inference_reporting/reference_methods.sh
COLORIST_DEVICES="${COLORIST_DEVICES:-cuda cpu}"

# Which methods to benchmark. Empty means all of them, which is the default and
# what a full run wants.
#
# Filling a single missing cell is otherwise absurdly expensive: stytr2_cpu was
# the one gap in the 13x2 grid after 2026-09-06, and without this the only way
# to get it was a ~6 h pass over all thirteen CPU methods to redo twelve rows
# that were already on disk.
#
#   COLORIST_DEVICES=cpu COLORIST_METHODS=stytr2 \
#       bash scripts/inference_reporting/reference_methods.sh
COLORIST_METHODS="${COLORIST_METHODS:-}"

# Every method name the category lists below can dispatch, so a typo in
# COLORIST_METHODS is a loud error rather than a run that quietly benchmarks
# nothing and exits 0. This driver has already shipped one silent no-op.
REQUESTED_SEEN=()

method_is_selected() {
    local candidate=$1
    if [ -z "$COLORIST_METHODS" ]; then
        return 0
    fi
    local wanted
    for wanted in $COLORIST_METHODS; do
        if [ "$wanted" = "$candidate" ]; then
            return 0
        fi
    done
    return 1
}

# Helper function to run the requested device evaluations for a method
run_full_evaluation() {
    local method=$1
    local requires_weights=$2
    local device

    if ! method_is_selected "$method"; then
        return 0
    fi
    REQUESTED_SEEN+=("$method")

    for device in $COLORIST_DEVICES; do
        if [ "$device" = "cuda" ]; then
            log_header "GPU Evaluation: $method"
            if evaluate_method "$method" "$requires_weights" "cuda" \
                    $GPU_NUM_ITERATIONS $GPU_NUM_WARMUP; then
                SUCCESSFUL_GPU+=("$method")
            else
                if [ -z "$(get_weights_path "$method")" ]; then
                    SKIPPED_METHODS+=("$method")
                    return 1
                fi
                FAILED_METHODS+=("${method}_gpu")
            fi
        else
            log_header "CPU Evaluation: $method"
            if evaluate_method "$method" "$requires_weights" "cpu" \
                    $CPU_NUM_ITERATIONS $CPU_NUM_WARMUP; then
                SUCCESSFUL_CPU+=("$method")
            else
                FAILED_METHODS+=("${method}_cpu")
            fi
        fi
    done
}

# ============================================================================
# Training-Required Style Transfer Methods
# ============================================================================
log_header "Category 1: Training-Required Style Transfer Methods"
echo "Methods: ${TRAINING_REQUIRED_METHODS[*]}"

for method in "${TRAINING_REQUIRED_METHODS[@]}"; do
    run_full_evaluation "$method" "true"
done

# ============================================================================
# Training-Free Style Transfer Methods
# ============================================================================
log_header "Category 2: Training-Free Style Transfer Methods"
echo "Methods: ${TRAINING_FREE_METHODS[*]}"

for method in "${TRAINING_FREE_METHODS[@]}"; do
    # styleid and instantstyle don't need weights
    # diffuseit and diffstyle need pretrained weights
    # stylessp needs IP-Adapter
    if [ "$method" = "styleid" ] || [ "$method" = "instantstyle" ]; then
        requires_weights="false"
    else
        requires_weights="true"
    fi
    
    run_full_evaluation "$method" "$requires_weights"
done

# ============================================================================
# Photorealistic Color Transfer Methods
# ============================================================================
log_header "Category 3: Photorealistic Color Transfer Methods"
echo "Methods: ${PHOTOREALISTIC_METHODS[*]}"

for method in "${PHOTOREALISTIC_METHODS[@]}"; do
    run_full_evaluation "$method" "true"
done

# ============================================================================
# Medical Color Transfer Methods
# ============================================================================
log_header "Category 4: Medical Color Transfer Methods"
echo "Methods: ${MEDICAL_METHODS[*]}"

for method in "${MEDICAL_METHODS[@]}"; do
    run_full_evaluation "$method" "true"
done

# ============================================================================
# Summary Report
# ============================================================================
log_header "Evaluation Summary"

echo ""
echo "GPU Evaluations Successful (${#SUCCESSFUL_GPU[@]}):"
for method in "${SUCCESSFUL_GPU[@]}"; do
    echo "  ✓ ${method}_gpu"
done

echo ""
echo "CPU Evaluations Successful (${#SUCCESSFUL_CPU[@]}):"
for method in "${SUCCESSFUL_CPU[@]}"; do
    echo "  ✓ ${method}_cpu"
done

echo ""
echo "Skipped - Missing Weights (${#SKIPPED_METHODS[@]}):"
for method in "${SKIPPED_METHODS[@]}"; do
    echo "  ⚠ $method"
done

echo ""
echo "Failed (${#FAILED_METHODS[@]}):"
for method in "${FAILED_METHODS[@]}"; do
    echo "  ✗ $method"
done

echo ""
if [ -n "$COLORIST_METHODS" ]; then
    # A filter that matches nothing must fail loudly. Silently benchmarking zero
    # methods and exiting 0 is exactly how the commented-out GPU pass hid.
    # Written as if-blocks, not "[ ... ] && ...": this script runs under set -e,
    # where a bare test that evaluates false is a failing statement and would
    # abort the run here instead of reporting.
    UNKNOWN=()
    for wanted in $COLORIST_METHODS; do
        found=0
        for seen in ${REQUESTED_SEEN[@]+"${REQUESTED_SEEN[@]}"}; do
            if [ "$seen" = "$wanted" ]; then
                found=1
                break
            fi
        done
        if [ $found -eq 0 ]; then
            UNKNOWN+=("$wanted")
        fi
    done
    if [ ${#UNKNOWN[@]} -gt 0 ]; then
        log_error "COLORIST_METHODS named ${#UNKNOWN[@]} method(s) this driver never ran: ${UNKNOWN[*]}"
        log_error "Check the spelling against the category lists at the top of this script."
        exit 1
    fi
fi

echo ""
echo "Results saved to: $OUTPUT_PATH/inference_speed/$DATASET/metrics.json"
echo "Error log saved to: $OUTPUT_PATH/inference_speed/$DATASET/error_log.json"
echo ""
log_header "Done"
