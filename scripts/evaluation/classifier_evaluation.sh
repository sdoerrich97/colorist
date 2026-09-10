#!/bin/bash
# ============================================================================
# Classifier Evaluation Script
# ============================================================================
# Evaluates trained classifier models across all datasets, methods, 
# classifiers, and seeds.
#
# Method Categories:
# - Baseline augmentations: aug_mix, auto_augment, color_jitter, gray_scale, 
#   rand_augment, random_erasing, random_flip, random_resized_crop, 
#   targeted_augment, trivial_augment, none
# - Colorist color transfer DA: color_transfer-<space>-<strategy>-mean_std-<pct>percent
# - Reference color/style transfer DA: adain, adaattn, artflow, efdm, etc.
#   with variable augmentation percentages
# - DomainBed DG methods: ERM, IB_ERM, Mixup, RSC, SD, SelfReg
# - Single Domain Generalization: JiGen, ADA, MEADA, L2D, ADVST, ACVC, CCSA, 
#   RSDA, PDEN, MMLD, MixStyle, StyDeSty
#
# Usage: bash scripts/evaluation/classifier_evaluation.sh
# ============================================================================

# Note: Do NOT use 'set -e' here. The script handles errors per-method
# via if/else and counters. 'set -e' would abort on ((count++)) when
# the counter is 0 (bash arithmetic returns exit code 1 for falsy values).

# ============================================================================
# Configuration
# ============================================================================

# Paths (local development - host machine)
DATA_PATH="/data/local/colorist/data"
OUTPUT_PATH="${COLORIST_RESULTS:-/data/local/colorist/results}"
MODELS_PATH="/data/local/colorist/models/training"

# Docker configuration
USE_DOCKER=true
DOCKER_IMAGE="colorist:production"
PROJECT_PATH="/home/staff/sdoerric/research/colorist"

# GPU configuration
GPU_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Evaluation settings
INPUT_SIZE=224
BATCH_SIZE=256
NUM_WORKERS=4

# ============================================================================
# Dataset Configuration
# ============================================================================
# Override with COLORIST_DATASETS to evaluate a subset, e.g. after new weights
# land for only some benchmarks:
#   COLORIST_DATASETS="retina peripheral_blood" bash scripts/evaluation/...
# metrics.json is merged, not overwritten, so a subset run leaves the other
# datasets' rows intact.
DATASETS=(
    "epistr"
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
    "retina"
    "camelyon17wilds"
    "bone_marrow_smears_and_peripheral_blood"
)

if [ -n "${COLORIST_DATASETS:-}" ]; then
    # Word-split deliberately: the override is a space-separated list.
    # The :- is redundant inside this guard but keeps the invariant that no
    # variable in this script is ever dereferenced bare, which is what
    # tests/test_evaluation_drivers.py enforces.
    # shellcheck disable=SC2206
    DATASETS=( ${COLORIST_DATASETS:-} )
fi

# ============================================================================
# Classifier Configuration
# ============================================================================
CLASSIFIERS=(
    "densenet121"
)

# ============================================================================
# Method Definitions
# ============================================================================

# Baseline augmentation methods (single augmentation).
# These are the Table 3 rows and the p=0 anchor of the probability sweep, so
# they must stay enabled. Commenting the array out does not disable the loop
# below, it just makes it iterate zero times without any warning.
BASELINE_AUGMENTATIONS=(
    "none"
    "aug_mix"
    "auto_augment"
    "color_jitter"
    "gray_scale"
    "rand_augment"
    "random_erasing"
    "random_flip"
    "random_resized_crop"
    "targeted_augment"
    "trivial_augment"
)

# ----------------------------------------------------------------------------
# Colorist color transfer configuration
# Filename: <dataset>-<classifier>-color_transfer-<space>-<strategy>-mean_std-<pct>percent-seed<seed>.pth
# ----------------------------------------------------------------------------
COLORIST_COLOR_SPACES=(
    "rgb"
    # "lab"
    # "hed"
    # "hsv"
    # "hsi"
    # "hsd"
    # "lch"
    # "luv"
    # "yuv"
    # "ycbcr"
    # "yiq"
    # "ypbpr"
    # "ydbdr"
)

COLORIST_STRATEGIES=(
    "direct"
    # "regional"
    # "advanced"
)

# The matching algorithm. Must stay set: it is interpolated into both the
# weights path and the metrics.json method key, and an empty value silently
# builds "...-rgb-direct--30percent-..." paths that never resolve, so every
# Colorist evaluation is counted as skipped and the run produces no rows.
COLORIST_MATCHING="mean_std"

# Augmentation percentages (used for colorist and reference color transfer)
AUGMENTATION_PERCENTAGES=(
    5 10 15 20 25 30 35 40 45 50
    55 60 65 70 75 80 85 90 95 100
)

# ----------------------------------------------------------------------------
# Reference color/style transfer data augmentation methods
# Filename: <dataset>-<classifier>-color_transfer-<method>-<pct>percent-seed<seed>.pth
# ----------------------------------------------------------------------------
# Intentionally empty: deep generative methods used as training augmentation
# were the dropped supplement section, and only 6 of the 16 were ever trained.
# Declare the array so the loop below is well defined; re-populate from the
# list here to re-enable.
#   adain adaattn artflow efdm iecontrast mast sanet styleformer stytr2
#   photonas deeppreset modflows wct2 contrimix sgvits stylizing_vit
COLOR_TRANSFER_METHODS=()

# DomainBed domain generalization methods.
# These are Table 3 rows and must stay enabled.
DOMAINBED_METHODS=(
    "ERM"
    "IB_ERM"
    "Mixup"
    "RSC"
    "SD"
    "SelfReg"
)

# Single Domain Generalization methods
# Intentionally empty: the single-domain-generalization methods are not part of
# this paper. Declare the array so the loop below is well defined; re-populate
# from the list here to re-enable.
#   JiGen ADA MEADA L2D ADVST ACVC CCSA RSDA PDEN MMLD MixStyle StyDeSty
SDG_METHODS=()

# Seeds to evaluate
SEEDS=(71397589 133560673 265017005)

# ----------------------------------------------------------------------------
# Method overrides, for topping up a few cells without re-running everything
# ----------------------------------------------------------------------------
# Space-separated lists; an empty string disables that category. Refilling a
# handful of (dataset, method) cells otherwise costs a full grid: eight
# datasets across every baseline, the twenty-point Colorist sweep and every
# DomainBed method is ~888 evaluations to produce ~96 useful ones.
#
#   COLORIST_DATASETS="dermamnist tissuemnist" \
#   COLORIST_BASELINES="" COLORIST_PERCENTAGES="" \
#   COLORIST_DOMAINBED="SD SelfReg" bash scripts/evaluation/classifier_evaluation.sh
#
# Tested with ${VAR+x} rather than -n "$VAR", so an explicitly empty value
# overrides to "skip" instead of falling through to the default.
if [ -n "${COLORIST_BASELINES+x}" ]; then
    # shellcheck disable=SC2206
    BASELINE_AUGMENTATIONS=( ${COLORIST_BASELINES:-} )
fi
if [ -n "${COLORIST_DOMAINBED+x}" ]; then
    # shellcheck disable=SC2206
    DOMAINBED_METHODS=( ${COLORIST_DOMAINBED:-} )
fi
if [ -n "${COLORIST_PERCENTAGES+x}" ]; then
    # shellcheck disable=SC2206
    AUGMENTATION_PERCENTAGES=( ${COLORIST_PERCENTAGES:-} )
fi

# ============================================================================
# Preflight: required scalars must be non-empty
# ============================================================================
# These are interpolated into weights paths and metrics.json keys. An empty
# value does not error, it builds a path that never resolves, and the run then
# reports "skipped" and exits 0 with nothing evaluated. Fail loudly instead.
for _required in COLORIST_MATCHING DATA_PATH OUTPUT_PATH MODELS_PATH; do
    if [ -z "${!_required:-}" ]; then
        echo "✗ Required variable '${_required}' is empty or unset." >&2
        echo "  Set it in the configuration block before running." >&2
        exit 1
    fi
done
unset _required

if [ ! -d "$MODELS_PATH" ]; then
    echo "✗ MODELS_PATH does not exist: $MODELS_PATH" >&2
    exit 1
fi

# Create the output directory as the invoking user BEFORE any docker run.
# `docker run -v <missing path>:/app/results` creates the host path itself, as
# root, and the container runs with --user $(id -u):$(id -g). The result is a
# root-owned directory the container cannot write to, so every evaluation dies
# with PermissionError on /app/results and the run reports zero successes. This
# bites precisely when COLORIST_RESULTS points somewhere new, which is the
# normal case for a fresh campaign.
mkdir -p "$OUTPUT_PATH"

if [ ! -w "$OUTPUT_PATH" ]; then
    echo "✗ OUTPUT_PATH is not writable: $OUTPUT_PATH" >&2
    echo "  owner: $(stat -c '%U:%G' "$OUTPUT_PATH" 2>/dev/null), you: $(id -un):$(id -gn)" >&2
    echo "  A root-owned results dir is usually one docker created from a" >&2
    echo "  previous run with a missing path. Remove it and re-run." >&2
    exit 1
fi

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

# Function to construct weights path for baseline augmentations
get_baseline_weights_path() {
    local dataset=$1
    local classifier=$2
    local method=$3
    local seed=$4
    
    # Baseline augmentations: <dataset>-<classifier>-<method>-seed<seed>.pth
    echo "${MODELS_PATH}/${dataset}-${classifier}-${method}-seed${seed}.pth"
}

# Function to construct weights path for color transfer methods
get_color_transfer_weights_path() {
    local dataset=$1
    local classifier=$2
    local method=$3
    local seed=$4
    local pct=$5
    
    # Color transfer: <dataset>-<classifier>-color_transfer-<method>-<pct>percent-seed<seed>.pth
    echo "${MODELS_PATH}/${dataset}-${classifier}-color_transfer-${method}-${pct}percent-seed${seed}.pth"
}

# Function to construct weights path for colorist color transfer
get_colorist_weights_path() {
    local dataset=$1
    local classifier=$2
    local space=$3
    local strategy=$4
    local matching=$5
    local pct=$6
    local seed=$7
    
    if [ "$strategy" = "direct" ]; then
        # Direct: <dataset>-<classifier>-color_transfer-<space>-<strategy>-<matching>-<pct>percent-seed<seed>.pth
        echo "${MODELS_PATH}/${dataset}-${classifier}-color_transfer-${space}-${strategy}-${matching}-${pct}percent-seed${seed}.pth"
    else
        # Regional: <dataset>-<classifier>-color_transfer-<space>-<strategy>-<pct>percent-sw02-seed<seed>.pth
        echo "${MODELS_PATH}/${dataset}-${classifier}-color_transfer-${space}-${strategy}-${pct}percent-sw02-seed${seed}.pth"
    fi
}

# Function to construct weights path for DomainBed methods
get_domainbed_weights_path() {
    local dataset=$1
    local classifier=$2
    local method=$3
    local seed=$4
    
    # DomainBed: <dataset>-<classifier>-<method>-seed<seed>.pth
    echo "${MODELS_PATH}/${dataset}-${classifier}-${method}-seed${seed}.pth"
}

# Function to construct weights path for SDG methods
get_sdg_weights_path() {
    local dataset=$1
    local classifier=$2
    local method=$3
    local seed=$4
    
    # SDG: <dataset>-<classifier>-<method>-seed<seed>.pth
    echo "${MODELS_PATH}/${dataset}-${classifier}-${method}-seed${seed}.pth"
}

# Function to run evaluation for a single model
evaluate_model() {
    local dataset=$1
    local classifier=$2
    local method=$3
    local seed=$4
    local weights_path=$5
    
    log_info "Evaluating: $dataset / $classifier / $method / seed$seed"
    
    # Check if weights exist
    if [ ! -f "$weights_path" ]; then
        log_warning "Weights not found: $weights_path"
        return 1
    fi
    
    if [ "$USE_DOCKER" = true ]; then
        # Run in Docker container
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
                --dataset "$dataset" \
                --data_path /app/data \
                --classifier "$classifier" \
                --method "$method" \
                --seed $seed \
                --weights_path "/app/models/$(basename $weights_path)" \
                --output_path /app/results \
                --input_size $INPUT_SIZE \
                --batch_size $BATCH_SIZE \
                --num_workers $NUM_WORKERS \
                --splits "train" "val" "test"
    else
        # Run directly
        python experiments/classifier_evaluation.py \
            --dataset "$dataset" \
            --data_path "$DATA_PATH" \
            --classifier "$classifier" \
            --method "$method" \
            --seed $seed \
            --weights_path "$weights_path" \
            --output_path "$OUTPUT_PATH" \
            --input_size $INPUT_SIZE \
            --batch_size $BATCH_SIZE \
            --num_workers $NUM_WORKERS \
            --splits "train" "val" "test"
    fi
    
    if [ $? -eq 0 ]; then
        log_success "$method completed successfully"
        return 0
    else
        log_error "$method failed"
        # Record the identity, not just the count. A failure here means the
        # weights file exists but could not be evaluated, which in this project
        # is almost always an empty checkpoint (a training run that saved {}).
        # A bare tally hides which cells are short a seed, and the per-dataset
        # tables report mean +/- std over whatever seeds survived.
        FAILURE_LEDGER+=("$dataset / $classifier / $method / seed$seed")
        return 1
    fi
}

# ============================================================================
# Main Execution
# ============================================================================

log_header "Classifier Evaluation - All Methods and Seeds"
echo "Models Path: $MODELS_PATH"
echo "Data Path: $DATA_PATH"
echo "Output Path: $OUTPUT_PATH"
echo "GPU: $GPU_DEVICES"
echo "Use Docker: $USE_DOCKER"
echo ""

# Track results
SUCCESSFUL_EVALS=0
FAILED_EVALS=0
SKIPPED_EVALS=0
FAILURE_LEDGER=()

# ============================================================================
# Evaluate All Combinations
# ============================================================================

for dataset in "${DATASETS[@]}"; do
    log_header "Dataset: $dataset"
    
    for classifier in "${CLASSIFIERS[@]}"; do
        echo ""
        echo "Classifier: $classifier"
        echo "-------------------------------------------------------------------"
        
        # ====================================================================
        # Baseline Augmentations
        # ====================================================================
        echo ""
        echo "Category: Baseline Augmentations"
        
        for method in "${BASELINE_AUGMENTATIONS[@]}"; do
            for seed in "${SEEDS[@]}"; do
                weights_path=$(get_baseline_weights_path "$dataset" "$classifier" "$method" "$seed")
                
                if evaluate_model "$dataset" "$classifier" "$method" "$seed" "$weights_path"; then
                    SUCCESSFUL_EVALS=$((SUCCESSFUL_EVALS + 1))
                else
                    if [ -f "$weights_path" ]; then
                        FAILED_EVALS=$((FAILED_EVALS + 1))
                    else
                        SKIPPED_EVALS=$((SKIPPED_EVALS + 1))
                    fi
                fi
            done
        done
        
        # ====================================================================
        # Color/Style Transfer DA (with variable percentages)
        # ====================================================================
        echo ""
        echo "Category: Reference Color/Style Transfer DA"
        
        for method in "${COLOR_TRANSFER_METHODS[@]}"; do
            for pct in "${AUGMENTATION_PERCENTAGES[@]}"; do
                for seed in "${SEEDS[@]}"; do
                    weights_path=$(get_color_transfer_weights_path "$dataset" "$classifier" "$method" "$seed" "$pct")
                    
                    # Use the method name with color_transfer prefix and percentage
                    method_full="color_transfer-${method}-${pct}percent"
                    
                    if evaluate_model "$dataset" "$classifier" "$method_full" "$seed" "$weights_path"; then
                        SUCCESSFUL_EVALS=$((SUCCESSFUL_EVALS + 1))
                    else
                        if [ -f "$weights_path" ]; then
                            FAILED_EVALS=$((FAILED_EVALS + 1))
                        else
                            SKIPPED_EVALS=$((SKIPPED_EVALS + 1))
                        fi
                    fi
                done
            done
        done
        
        # ====================================================================
        # Colorist Color Transfer DA (space x strategy x percentage)
        # ====================================================================
        echo ""
        echo "Category: Colorist Color Transfer DA"
        
        for space in "${COLORIST_COLOR_SPACES[@]}"; do
            for strategy in "${COLORIST_STRATEGIES[@]}"; do
                for pct in "${AUGMENTATION_PERCENTAGES[@]}"; do
                    for seed in "${SEEDS[@]}"; do
                        weights_path=$(get_colorist_weights_path "$dataset" "$classifier" "$space" "$strategy" "$COLORIST_MATCHING" "$pct" "$seed")
                        
                        # Use descriptive method name for the JSON key
                        if [ "$strategy" = "direct" ]; then
                            method_full="color_transfer-${space}-${strategy}-${COLORIST_MATCHING}-${pct}percent"
                        else
                            method_full="color_transfer-${space}-${strategy}-${pct}percent-sw02"
                        fi
                        
                        if evaluate_model "$dataset" "$classifier" "$method_full" "$seed" "$weights_path"; then
                            SUCCESSFUL_EVALS=$((SUCCESSFUL_EVALS + 1))
                        else
                            if [ -f "$weights_path" ]; then
                                FAILED_EVALS=$((FAILED_EVALS + 1))
                            else
                                SKIPPED_EVALS=$((SKIPPED_EVALS + 1))
                            fi
                        fi
                    done
                done
            done
        done
        
        # ====================================================================
        # DomainBed Methods
        # ====================================================================
        echo ""
        echo "Category: DomainBed DG Methods"
        
        for method in "${DOMAINBED_METHODS[@]}"; do
            for seed in "${SEEDS[@]}"; do
                weights_path=$(get_domainbed_weights_path "$dataset" "$classifier" "$method" "$seed")
                
                if evaluate_model "$dataset" "$classifier" "$method" "$seed" "$weights_path"; then
                    SUCCESSFUL_EVALS=$((SUCCESSFUL_EVALS + 1))
                else
                    if [ -f "$weights_path" ]; then
                        FAILED_EVALS=$((FAILED_EVALS + 1))
                    else
                        SKIPPED_EVALS=$((SKIPPED_EVALS + 1))
                    fi
                fi
            done
        done
        
        # ====================================================================
        # Single Domain Generalization
        # ====================================================================
        echo ""
        echo "Category: Single Domain Generalization"
        
        for method in "${SDG_METHODS[@]}"; do
            for seed in "${SEEDS[@]}"; do
                weights_path=$(get_sdg_weights_path "$dataset" "$classifier" "$method" "$seed")
                
                if evaluate_model "$dataset" "$classifier" "$method" "$seed" "$weights_path"; then
                    SUCCESSFUL_EVALS=$((SUCCESSFUL_EVALS + 1))
                else
                    if [ -f "$weights_path" ]; then
                        FAILED_EVALS=$((FAILED_EVALS + 1))
                    else
                        SKIPPED_EVALS=$((SKIPPED_EVALS + 1))
                    fi
                fi
            done
        done
    done
done

# ============================================================================
# Summary Report
# ============================================================================
log_header "Evaluation Summary"

echo ""
echo "Total Evaluations:"
echo "  ✓ Successful: $SUCCESSFUL_EVALS"
echo "  ⚠ Skipped (missing weights): $SKIPPED_EVALS"
echo "  ✗ Failed: $FAILED_EVALS"

if [ ${#FAILURE_LEDGER[@]} -gt 0 ]; then
    echo ""
    echo "Failed evaluations (weights present but unusable):"
    printf '  ✗ %s\n' "${FAILURE_LEDGER[@]}"
    echo ""
    echo "Each of these leaves its (dataset, method) cell short a seed. Check the"
    echo "checkpoint size: ~1.5 KB means the training run saved an empty state dict."
fi

TOTAL=$((SUCCESSFUL_EVALS + FAILED_EVALS + SKIPPED_EVALS))
echo ""
echo "Total attempts: $TOTAL"

echo ""
echo "Results saved to: $OUTPUT_PATH/classifier_evaluation/metrics.json"
echo ""
log_header "Done"
