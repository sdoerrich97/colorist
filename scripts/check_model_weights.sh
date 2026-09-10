#!/bin/bash
# ============================================================================
# Model Weights Availability Checker
# ============================================================================
# Purpose: Check whether all expected model weights are present for:
#   1. Pretraining weights (style transfer models)
#   2. Training weights (classifier models across all methods)
# Usage: bash scripts/check_model_weights.sh
# ============================================================================

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# ============================================================================
# Configuration
# ============================================================================

PRETRAINING_DIR="/data/local/colorist/models/pretraining"
TRAINING_DIR="/data/local/colorist/models/training"

# Datasets for pretraining
PRETRAINING_DATASETS=(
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

# Style transfer methods for pretraining
STYLE_TRANSFER_METHODS=(
    "adain"
    # "adaattn"
    "artflow"
    "iecontrast"
    "efdm"
    "mast"
    "sanet"
    "styleformer"
    "stytr2"
    "contrimix"
    "sgvits"
    "stylizing_vit"
)

# Datasets for training (same as pretraining)
TRAINING_DATASETS=("${PRETRAINING_DATASETS[@]}")

# Seeds
SEEDS=(265017005 133560673 71397589)

# Classifier
CLASSIFIERS=("densenet121")

# Baseline augmentations
BASELINE_AUGMENTATIONS=(
    "aug_mix"
    "auto_augment"
    "color_jitter"
    "gray_scale"
    "none"
    "rand_augment"
    "random_erasing"
    "random_flip"
    "random_resized_crop"
    "targeted_augment"
    "trivial_augment"
)

# DomainBed methods
DOMAINBED_METHODS=(
    "ERM"
    "Mixup"
    "RSC"
    "SD"
    "SelfReg"
    "IB_ERM"
)

# Colorist Strategies
# COLORIST_SUBS=("rgb-direct" "lab-direct" "lab-regional")
COLORIST_SUBS=("rgb-direct" "lab-regional")

# Colorist percentages
COLORIST_PERCENTAGES=(30 33 35)

# Color transfer methods
# COLOR_TRANSFER_METHODS=(
#     "adain"
#     # "adaattn"
#     "artflow"
#     "iecontrast"
#     "efdm"
#     "mast"
#     "sanet"
#     "styleformer"
#     "stytr2"
#     "contrimix"
#     "sgvits"
#     "stylizing_vit"
#     "deeppreset"
#     "modflows"
#     "wct2"
# )

# # Color transfer percentages
# COLOR_TRANSFER_PERCENTAGES=(30 33 35)

# SDG methods
# SDG_METHODS=(
#     "JiGen"
#     "ADA"
#     "MEADA"
#     "L2D"
#     "ADVST"
#     "ACVC"
#     "CCSA"
#     "RSDA"
#     "PDEN"
#     "MMLD"
#     "MixStyle"
#     "StyDeSty"
# )

# ============================================================================
# Helper Functions
# ============================================================================

# Counters
TOTAL_EXPECTED=0
TOTAL_FOUND=0
TOTAL_MISSING=0

# Arrays for missing files (per section)
declare -a MISSING_FILES

check_file() {
    local filepath="$1"
    local label="$2"
    TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
    if [ -f "$filepath" ]; then
        TOTAL_FOUND=$((TOTAL_FOUND + 1))
        return 0
    else
        TOTAL_MISSING=$((TOTAL_MISSING + 1))
        MISSING_FILES+=("$label")
        return 1
    fi
}

print_section_header() {
    echo ""
    echo -e "${BOLD}${CYAN}========================================================================${NC}"
    echo -e "${BOLD}${CYAN}  $1${NC}"
    echo -e "${BOLD}${CYAN}========================================================================${NC}"
}

print_subsection_header() {
    echo ""
    echo -e "${BOLD}  --- $1 ---${NC}"
}

print_category_summary() {
    local category="$1"
    local expected="$2"
    local found="$3"
    local missing=$((expected - found))
    
    if [ $missing -eq 0 ]; then
        echo -e "  ${GREEN}✓${NC} ${category}: ${found}/${expected} (complete)"
    else
        echo -e "  ${RED}✗${NC} ${category}: ${found}/${expected} (${RED}${missing} missing${NC})"
    fi
}

# ============================================================================
# PART 1: Check Pretraining Weights
# ============================================================================

print_section_header "PART 1: Pretraining Weights (Style Transfer Models)"
echo -e "  Directory: ${PRETRAINING_DIR}"
echo -e "  Format: <DATASET>-<DATASET>_<METHOD>.pth"

if [ ! -d "$PRETRAINING_DIR" ]; then
    echo -e "  ${RED}ERROR: Directory does not exist!${NC}"
else
    SECTION_EXPECTED=0
    SECTION_FOUND=0
    SECTION_MISSING_FILES=()
    
    # Per-method tracking
    declare -A METHOD_EXPECTED
    declare -A METHOD_FOUND
    declare -A METHOD_MISSING_LIST
    
    # Per-dataset tracking
    declare -A DATASET_EXPECTED
    declare -A DATASET_FOUND
    
    for METHOD in "${STYLE_TRANSFER_METHODS[@]}"; do
        METHOD_EXPECTED[$METHOD]=0
        METHOD_FOUND[$METHOD]=0
        METHOD_MISSING_LIST[$METHOD]=""
    done
    
    for DATASET in "${PRETRAINING_DATASETS[@]}"; do
        DATASET_EXPECTED[$DATASET]=0
        DATASET_FOUND[$DATASET]=0
    done
    
    for DATASET in "${PRETRAINING_DATASETS[@]}"; do
        for METHOD in "${STYLE_TRANSFER_METHODS[@]}"; do
            FILENAME="${DATASET}-${DATASET}_${METHOD}.pth"
            FILEPATH="${PRETRAINING_DIR}/${FILENAME}"
            SECTION_EXPECTED=$((SECTION_EXPECTED + 1))
            METHOD_EXPECTED[$METHOD]=$((${METHOD_EXPECTED[$METHOD]} + 1))
            DATASET_EXPECTED[$DATASET]=$((${DATASET_EXPECTED[$DATASET]} + 1))
            
            if [ -f "$FILEPATH" ]; then
                SECTION_FOUND=$((SECTION_FOUND + 1))
                METHOD_FOUND[$METHOD]=$((${METHOD_FOUND[$METHOD]} + 1))
                DATASET_FOUND[$DATASET]=$((${DATASET_FOUND[$DATASET]} + 1))
            else
                SECTION_MISSING_FILES+=("$FILENAME")
                METHOD_MISSING_LIST[$METHOD]="${METHOD_MISSING_LIST[$METHOD]}    - ${DATASET}\n"
            fi
            
            TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
            if [ -f "$FILEPATH" ]; then
                TOTAL_FOUND=$((TOTAL_FOUND + 1))
            else
                TOTAL_MISSING=$((TOTAL_MISSING + 1))
            fi
        done
    done
    
    SECTION_MISSING=$((SECTION_EXPECTED - SECTION_FOUND))
    
    print_subsection_header "Summary by Method"
    for METHOD in "${STYLE_TRANSFER_METHODS[@]}"; do
        local_missing=$((${METHOD_EXPECTED[$METHOD]} - ${METHOD_FOUND[$METHOD]}))
        if [ $local_missing -eq 0 ]; then
            printf "  ${GREEN}✓${NC} %-20s %d/%d (complete)\n" "$METHOD" "${METHOD_FOUND[$METHOD]}" "${METHOD_EXPECTED[$METHOD]}"
        else
            printf "  ${RED}✗${NC} %-20s %d/%d (${RED}%d missing${NC})\n" "$METHOD" "${METHOD_FOUND[$METHOD]}" "${METHOD_EXPECTED[$METHOD]}" "$local_missing"
            echo -e "${METHOD_MISSING_LIST[$METHOD]}" | head -20
        fi
    done
    
    print_subsection_header "Summary by Dataset"
    for DATASET in "${PRETRAINING_DATASETS[@]}"; do
        local_missing=$((${DATASET_EXPECTED[$DATASET]} - ${DATASET_FOUND[$DATASET]}))
        if [ $local_missing -eq 0 ]; then
            printf "  ${GREEN}✓${NC} %-45s %d/%d (complete)\n" "$DATASET" "${DATASET_FOUND[$DATASET]}" "${DATASET_EXPECTED[$DATASET]}"
        else
            printf "  ${RED}✗${NC} %-45s %d/%d (${RED}%d missing${NC})\n" "$DATASET" "${DATASET_FOUND[$DATASET]}" "${DATASET_EXPECTED[$DATASET]}" "$local_missing"
        fi
    done
    
    print_subsection_header "Pretraining Overall"
    if [ $SECTION_MISSING -eq 0 ]; then
        echo -e "  ${GREEN}✓ ALL PRETRAINING WEIGHTS PRESENT: ${SECTION_FOUND}/${SECTION_EXPECTED}${NC}"
    else
        echo -e "  ${RED}✗ MISSING ${SECTION_MISSING} PRETRAINING WEIGHTS: ${SECTION_FOUND}/${SECTION_EXPECTED}${NC}"
        echo ""
        echo "  Missing files:"
        for f in "${SECTION_MISSING_FILES[@]}"; do
            echo "    - $f"
        done
    fi
fi


# ============================================================================
# PART 2: Training Weights
# ============================================================================

print_section_header "PART 2: Training Weights (Classifier Models)"
echo -e "  Directory: ${TRAINING_DIR}"

if [ ! -d "$TRAINING_DIR" ]; then
    echo -e "  ${RED}ERROR: Directory does not exist!${NC}"
else

    # --------------------------------------------------------------------------
    # 2a. Baseline Augmentations
    # --------------------------------------------------------------------------
    print_subsection_header "2a. Baseline Augmentations"
    echo "  Format: <DATASET>-<CLASSIFIER>-<AUGMENTATION>-seed<SEED>.pth"
    
    BASELINE_EXPECTED=0
    BASELINE_FOUND=0
    BASELINE_MISSING_FILES=()
    
    declare -A BASELINE_AUG_EXPECTED
    declare -A BASELINE_AUG_FOUND
    declare -A BASELINE_AUG_MISSING_LIST
    
    for AUG in "${BASELINE_AUGMENTATIONS[@]}"; do
        BASELINE_AUG_EXPECTED[$AUG]=0
        BASELINE_AUG_FOUND[$AUG]=0
        BASELINE_AUG_MISSING_LIST[$AUG]=""
    done
    
    for DATASET in "${TRAINING_DATASETS[@]}"; do
        for CLASSIFIER in "${CLASSIFIERS[@]}"; do
            for AUG in "${BASELINE_AUGMENTATIONS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    FILENAME="${DATASET}-${CLASSIFIER}-${AUG}-seed${SEED}.pth"
                    FILEPATH="${TRAINING_DIR}/${FILENAME}"
                    BASELINE_EXPECTED=$((BASELINE_EXPECTED + 1))
                    BASELINE_AUG_EXPECTED[$AUG]=$((${BASELINE_AUG_EXPECTED[$AUG]} + 1))
                    TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
                    
                    if [ -f "$FILEPATH" ]; then
                        BASELINE_FOUND=$((BASELINE_FOUND + 1))
                        BASELINE_AUG_FOUND[$AUG]=$((${BASELINE_AUG_FOUND[$AUG]} + 1))
                        TOTAL_FOUND=$((TOTAL_FOUND + 1))
                    else
                        BASELINE_MISSING_FILES+=("$FILENAME")
                        BASELINE_AUG_MISSING_LIST[$AUG]="${BASELINE_AUG_MISSING_LIST[$AUG]}      ${DATASET} seed${SEED}\n"
                        TOTAL_MISSING=$((TOTAL_MISSING + 1))
                    fi
                done
            done
        done
    done
    
    for AUG in "${BASELINE_AUGMENTATIONS[@]}"; do
        local_missing=$((${BASELINE_AUG_EXPECTED[$AUG]} - ${BASELINE_AUG_FOUND[$AUG]}))
        if [ $local_missing -eq 0 ]; then
            printf "  ${GREEN}✓${NC} %-25s %d/%d (complete)\n" "$AUG" "${BASELINE_AUG_FOUND[$AUG]}" "${BASELINE_AUG_EXPECTED[$AUG]}"
        else
            printf "  ${RED}✗${NC} %-25s %d/%d (${RED}%d missing${NC})\n" "$AUG" "${BASELINE_AUG_FOUND[$AUG]}" "${BASELINE_AUG_EXPECTED[$AUG]}" "$local_missing"
            echo -e "${BASELINE_AUG_MISSING_LIST[$AUG]}" | head -20
            local_total_missing=$(echo -e "${BASELINE_AUG_MISSING_LIST[$AUG]}" | grep -c '[^ ]' || true)
            if [ "$local_total_missing" -gt 20 ] 2>/dev/null; then
                echo "      ... and more"
            fi
        fi
    done
    
    BASELINE_MISSING=$((BASELINE_EXPECTED - BASELINE_FOUND))
    echo ""
    print_category_summary "Baseline Total" $BASELINE_EXPECTED $BASELINE_FOUND

    # --------------------------------------------------------------------------
    # 2b. DomainBed Methods
    # --------------------------------------------------------------------------
    print_subsection_header "2b. DomainBed Methods"
    echo "  Format: <DATASET>-<CLASSIFIER>-<METHOD>-seed<SEED>.pth"
    
    DB_EXPECTED=0
    DB_FOUND=0
    DB_MISSING_FILES=()
    
    declare -A DB_METHOD_EXPECTED
    declare -A DB_METHOD_FOUND
    declare -A DB_METHOD_MISSING_LIST
    
    for METHOD in "${DOMAINBED_METHODS[@]}"; do
        DB_METHOD_EXPECTED[$METHOD]=0
        DB_METHOD_FOUND[$METHOD]=0
        DB_METHOD_MISSING_LIST[$METHOD]=""
    done
    
    for DATASET in "${TRAINING_DATASETS[@]}"; do
        for CLASSIFIER in "${CLASSIFIERS[@]}"; do
            for METHOD in "${DOMAINBED_METHODS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    FILENAME="${DATASET}-${CLASSIFIER}-${METHOD}-seed${SEED}.pth"
                    FILEPATH="${TRAINING_DIR}/${FILENAME}"
                    DB_EXPECTED=$((DB_EXPECTED + 1))
                    DB_METHOD_EXPECTED[$METHOD]=$((${DB_METHOD_EXPECTED[$METHOD]} + 1))
                    TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
                    
                    if [ -f "$FILEPATH" ]; then
                        DB_FOUND=$((DB_FOUND + 1))
                        DB_METHOD_FOUND[$METHOD]=$((${DB_METHOD_FOUND[$METHOD]} + 1))
                        TOTAL_FOUND=$((TOTAL_FOUND + 1))
                    else
                        DB_MISSING_FILES+=("$FILENAME")
                        DB_METHOD_MISSING_LIST[$METHOD]="${DB_METHOD_MISSING_LIST[$METHOD]}      ${DATASET} seed${SEED}\n"
                        TOTAL_MISSING=$((TOTAL_MISSING + 1))
                    fi
                done
            done
        done
    done
    
    for METHOD in "${DOMAINBED_METHODS[@]}"; do
        local_missing=$((${DB_METHOD_EXPECTED[$METHOD]} - ${DB_METHOD_FOUND[$METHOD]}))
        if [ $local_missing -eq 0 ]; then
            printf "  ${GREEN}✓${NC} %-25s %d/%d (complete)\n" "$METHOD" "${DB_METHOD_FOUND[$METHOD]}" "${DB_METHOD_EXPECTED[$METHOD]}"
        else
            printf "  ${RED}✗${NC} %-25s %d/%d (${RED}%d missing${NC})\n" "$METHOD" "${DB_METHOD_FOUND[$METHOD]}" "${DB_METHOD_EXPECTED[$METHOD]}" "$local_missing"
            echo -e "${DB_METHOD_MISSING_LIST[$METHOD]}" | head -20
            local_total_missing=$(echo -e "${DB_METHOD_MISSING_LIST[$METHOD]}" | grep -c '[^ ]' || true)
            if [ "$local_total_missing" -gt 20 ] 2>/dev/null; then
                echo "      ... and more"
            fi
        fi
    done
    
    DB_MISSING=$((DB_EXPECTED - DB_FOUND))
    echo ""
    print_category_summary "DomainBed Total" $DB_EXPECTED $DB_FOUND

    # --------------------------------------------------------------------------
    # 2c. Colorist Methods
    # --------------------------------------------------------------------------
    print_subsection_header "2c. Colorist Methods"
    
    COLORIST_EXPECTED=0
    COLORIST_FOUND=0
    COLORIST_MISSING_FILES=()
    
    # Track per sub-method
    declare -A COLORIST_SUB_EXPECTED
    declare -A COLORIST_SUB_FOUND
    declare -A COLORIST_SUB_MISSING_LIST
    
    for SUB in "${COLORIST_SUBS[@]}"; do
        COLORIST_SUB_EXPECTED[$SUB]=0
        COLORIST_SUB_FOUND[$SUB]=0
        COLORIST_SUB_MISSING_LIST[$SUB]=""
    done
    
    for DATASET in "${TRAINING_DATASETS[@]}"; do
        for CLASSIFIER in "${CLASSIFIERS[@]}"; do
            for PCT in "${COLORIST_PERCENTAGES[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    # RGB direct
                    FILENAME="${DATASET}-${CLASSIFIER}-color_transfer-rgb-direct-mean_std-${PCT}percent-seed${SEED}.pth"
                    FILEPATH="${TRAINING_DIR}/${FILENAME}"
                    COLORIST_EXPECTED=$((COLORIST_EXPECTED + 1))
                    COLORIST_SUB_EXPECTED["rgb-direct"]=$((${COLORIST_SUB_EXPECTED["rgb-direct"]} + 1))
                    TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
                    
                    if [ -f "$FILEPATH" ]; then
                        COLORIST_FOUND=$((COLORIST_FOUND + 1))
                        COLORIST_SUB_FOUND["rgb-direct"]=$((${COLORIST_SUB_FOUND["rgb-direct"]} + 1))
                        TOTAL_FOUND=$((TOTAL_FOUND + 1))
                    else
                        COLORIST_MISSING_FILES+=("$FILENAME")
                        COLORIST_SUB_MISSING_LIST["rgb-direct"]="${COLORIST_SUB_MISSING_LIST["rgb-direct"]}      ${DATASET} ${PCT}% seed${SEED}\n"
                        TOTAL_MISSING=$((TOTAL_MISSING + 1))
                    fi
                    
                    # LAB direct
                    FILENAME="${DATASET}-${CLASSIFIER}-color_transfer-lab-direct-mean_std-${PCT}percent-seed${SEED}.pth"
                    FILEPATH="${TRAINING_DIR}/${FILENAME}"
                    COLORIST_EXPECTED=$((COLORIST_EXPECTED + 1))
                    COLORIST_SUB_EXPECTED["lab-direct"]=$((${COLORIST_SUB_EXPECTED["lab-direct"]} + 1))
                    TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
                    
                    if [ -f "$FILEPATH" ]; then
                        COLORIST_FOUND=$((COLORIST_FOUND + 1))
                        COLORIST_SUB_FOUND["lab-direct"]=$((${COLORIST_SUB_FOUND["lab-direct"]} + 1))
                        TOTAL_FOUND=$((TOTAL_FOUND + 1))
                    else
                        COLORIST_MISSING_FILES+=("$FILENAME")
                        COLORIST_SUB_MISSING_LIST["lab-direct"]="${COLORIST_SUB_MISSING_LIST["lab-direct"]}      ${DATASET} ${PCT}% seed${SEED}\n"
                        TOTAL_MISSING=$((TOTAL_MISSING + 1))
                    fi
                    
                    # LAB regional
                    FILENAME="${DATASET}-${CLASSIFIER}-color_transfer-lab-regional-${PCT}percent-sw02-seed${SEED}.pth"
                    FILEPATH="${TRAINING_DIR}/${FILENAME}"
                    COLORIST_EXPECTED=$((COLORIST_EXPECTED + 1))
                    COLORIST_SUB_EXPECTED["lab-regional"]=$((${COLORIST_SUB_EXPECTED["lab-regional"]} + 1))
                    TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
                    
                    if [ -f "$FILEPATH" ]; then
                        COLORIST_FOUND=$((COLORIST_FOUND + 1))
                        COLORIST_SUB_FOUND["lab-regional"]=$((${COLORIST_SUB_FOUND["lab-regional"]} + 1))
                        TOTAL_FOUND=$((TOTAL_FOUND + 1))
                    else
                        COLORIST_MISSING_FILES+=("$FILENAME")
                        COLORIST_SUB_MISSING_LIST["lab-regional"]="${COLORIST_SUB_MISSING_LIST["lab-regional"]}      ${DATASET} ${PCT}% seed${SEED}\n"
                        TOTAL_MISSING=$((TOTAL_MISSING + 1))
                    fi
                done
            done
        done
    done
    
    for SUB in "${COLORIST_SUBS[@]}"; do
        local_missing=$((${COLORIST_SUB_EXPECTED[$SUB]} - ${COLORIST_SUB_FOUND[$SUB]}))
        if [ $local_missing -eq 0 ]; then
            printf "  ${GREEN}✓${NC} %-25s %d/%d (complete)\n" "$SUB" "${COLORIST_SUB_FOUND[$SUB]}" "${COLORIST_SUB_EXPECTED[$SUB]}"
        else
            printf "  ${RED}✗${NC} %-25s %d/%d (${RED}%d missing${NC})\n" "$SUB" "${COLORIST_SUB_FOUND[$SUB]}" "${COLORIST_SUB_EXPECTED[$SUB]}" "$local_missing"
            echo -e "${COLORIST_SUB_MISSING_LIST[$SUB]}" | head -20
            local_total_missing=$(echo -e "${COLORIST_SUB_MISSING_LIST[$SUB]}" | grep -c '[^ ]' || true)
            if [ "$local_total_missing" -gt 20 ] 2>/dev/null; then
                echo "      ... and more"
            fi
        fi
    done
    
    COLORIST_MISSING=$((COLORIST_EXPECTED - COLORIST_FOUND))
    echo ""
    print_category_summary "Colorist Total" $COLORIST_EXPECTED $COLORIST_FOUND

    # --------------------------------------------------------------------------
    # 2d. Color Transfer Methods (neural style transfer)
    # --------------------------------------------------------------------------
    print_subsection_header "2d. Color Transfer Methods (Neural Style Transfer)"
    echo "  Format: <DATASET>-<CLASSIFIER>-color_transfer-<METHOD>-<PCT>percent-seed<SEED>.pth"
    
    CT_EXPECTED=0
    CT_FOUND=0
    CT_MISSING_FILES=()
    
    declare -A CT_METHOD_EXPECTED
    declare -A CT_METHOD_FOUND
    declare -A CT_METHOD_MISSING_LIST
    
    for METHOD in "${COLOR_TRANSFER_METHODS[@]}"; do
        CT_METHOD_EXPECTED[$METHOD]=0
        CT_METHOD_FOUND[$METHOD]=0
        CT_METHOD_MISSING_LIST[$METHOD]=""
    done
    
    for DATASET in "${TRAINING_DATASETS[@]}"; do
        for CLASSIFIER in "${CLASSIFIERS[@]}"; do
            for METHOD in "${COLOR_TRANSFER_METHODS[@]}"; do
                for PCT in "${COLOR_TRANSFER_PERCENTAGES[@]}"; do
                    for SEED in "${SEEDS[@]}"; do
                        FILENAME="${DATASET}-${CLASSIFIER}-color_transfer-${METHOD}-${PCT}percent-seed${SEED}.pth"
                        FILEPATH="${TRAINING_DIR}/${FILENAME}"
                        CT_EXPECTED=$((CT_EXPECTED + 1))
                        CT_METHOD_EXPECTED[$METHOD]=$((${CT_METHOD_EXPECTED[$METHOD]} + 1))
                        TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
                        
                        if [ -f "$FILEPATH" ]; then
                            CT_FOUND=$((CT_FOUND + 1))
                            CT_METHOD_FOUND[$METHOD]=$((${CT_METHOD_FOUND[$METHOD]} + 1))
                            TOTAL_FOUND=$((TOTAL_FOUND + 1))
                        else
                            CT_MISSING_FILES+=("$FILENAME")
                            CT_METHOD_MISSING_LIST[$METHOD]="${CT_METHOD_MISSING_LIST[$METHOD]}      ${DATASET} ${PCT}% seed${SEED}\n"
                            TOTAL_MISSING=$((TOTAL_MISSING + 1))
                        fi
                    done
                done
            done
        done
    done
    
    for METHOD in "${COLOR_TRANSFER_METHODS[@]}"; do
        local_missing=$((${CT_METHOD_EXPECTED[$METHOD]} - ${CT_METHOD_FOUND[$METHOD]}))
        if [ $local_missing -eq 0 ]; then
            printf "  ${GREEN}✓${NC} %-25s %d/%d (complete)\n" "$METHOD" "${CT_METHOD_FOUND[$METHOD]}" "${CT_METHOD_EXPECTED[$METHOD]}"
        else
            printf "  ${RED}✗${NC} %-25s %d/%d (${RED}%d missing${NC})\n" "$METHOD" "${CT_METHOD_FOUND[$METHOD]}" "${CT_METHOD_EXPECTED[$METHOD]}" "$local_missing"
            echo -e "${CT_METHOD_MISSING_LIST[$METHOD]}" | head -20
            local_total_missing=$(echo -e "${CT_METHOD_MISSING_LIST[$METHOD]}" | grep -c '[^ ]' || true)
            if [ "$local_total_missing" -gt 20 ] 2>/dev/null; then
                echo "      ... and more"
            fi
        fi
    done
    
    CT_MISSING=$((CT_EXPECTED - CT_FOUND))
    echo ""
    print_category_summary "Color Transfer Total" $CT_EXPECTED $CT_FOUND

    # --------------------------------------------------------------------------
    # 2e. SDG Methods
    # --------------------------------------------------------------------------
    print_subsection_header "2e. SDG Methods (Single Domain Generalization)"
    echo "  Format: <DATASET>-<CLASSIFIER>-<METHOD>-seed<SEED>.pth"
    
    SDG_EXPECTED=0
    SDG_FOUND=0
    SDG_MISSING_FILES=()
    
    declare -A SDG_METHOD_EXPECTED
    declare -A SDG_METHOD_FOUND
    declare -A SDG_METHOD_MISSING_LIST
    
    for METHOD in "${SDG_METHODS[@]}"; do
        SDG_METHOD_EXPECTED[$METHOD]=0
        SDG_METHOD_FOUND[$METHOD]=0
        SDG_METHOD_MISSING_LIST[$METHOD]=""
    done
    
    for DATASET in "${TRAINING_DATASETS[@]}"; do
        for CLASSIFIER in "${CLASSIFIERS[@]}"; do
            for METHOD in "${SDG_METHODS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    FILENAME="${DATASET}-${CLASSIFIER}-${METHOD}-seed${SEED}.pth"
                    FILEPATH="${TRAINING_DIR}/${FILENAME}"
                    SDG_EXPECTED=$((SDG_EXPECTED + 1))
                    SDG_METHOD_EXPECTED[$METHOD]=$((${SDG_METHOD_EXPECTED[$METHOD]} + 1))
                    TOTAL_EXPECTED=$((TOTAL_EXPECTED + 1))
                    
                    if [ -f "$FILEPATH" ]; then
                        SDG_FOUND=$((SDG_FOUND + 1))
                        SDG_METHOD_FOUND[$METHOD]=$((${SDG_METHOD_FOUND[$METHOD]} + 1))
                        TOTAL_FOUND=$((TOTAL_FOUND + 1))
                    else
                        SDG_MISSING_FILES+=("$FILENAME")
                        SDG_METHOD_MISSING_LIST[$METHOD]="${SDG_METHOD_MISSING_LIST[$METHOD]}      ${DATASET} seed${SEED}\n"
                        TOTAL_MISSING=$((TOTAL_MISSING + 1))
                    fi
                done
            done
        done
    done
    
    for METHOD in "${SDG_METHODS[@]}"; do
        local_missing=$((${SDG_METHOD_EXPECTED[$METHOD]} - ${SDG_METHOD_FOUND[$METHOD]}))
        if [ $local_missing -eq 0 ]; then
            printf "  ${GREEN}✓${NC} %-25s %d/%d (complete)\n" "$METHOD" "${SDG_METHOD_FOUND[$METHOD]}" "${SDG_METHOD_EXPECTED[$METHOD]}"
        else
            printf "  ${RED}✗${NC} %-25s %d/%d (${RED}%d missing${NC})\n" "$METHOD" "${SDG_METHOD_FOUND[$METHOD]}" "${SDG_METHOD_EXPECTED[$METHOD]}" "$local_missing"
            echo -e "${SDG_METHOD_MISSING_LIST[$METHOD]}" | head -20
            local_total_missing=$(echo -e "${SDG_METHOD_MISSING_LIST[$METHOD]}" | grep -c '[^ ]' || true)
            if [ "$local_total_missing" -gt 20 ] 2>/dev/null; then
                echo "      ... and more"
            fi
        fi
    done
    
    SDG_MISSING=$((SDG_EXPECTED - SDG_FOUND))
    echo ""
    print_category_summary "SDG Total" $SDG_EXPECTED $SDG_FOUND

    # --------------------------------------------------------------------------
    # Training Per-Dataset Summary
    # --------------------------------------------------------------------------
    print_subsection_header "Training Weights - Per Dataset Summary"
    
    for DATASET in "${TRAINING_DATASETS[@]}"; do
        DS_EXPECTED=0
        DS_FOUND=0
        
        for CLASSIFIER in "${CLASSIFIERS[@]}"; do
            # Baseline
            for AUG in "${BASELINE_AUGMENTATIONS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    DS_EXPECTED=$((DS_EXPECTED + 1))
                    [ -f "${TRAINING_DIR}/${DATASET}-${CLASSIFIER}-${AUG}-seed${SEED}.pth" ] && DS_FOUND=$((DS_FOUND + 1))
                done
            done
            # DomainBed
            for METHOD in "${DOMAINBED_METHODS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    DS_EXPECTED=$((DS_EXPECTED + 1))
                    [ -f "${TRAINING_DIR}/${DATASET}-${CLASSIFIER}-${METHOD}-seed${SEED}.pth" ] && DS_FOUND=$((DS_FOUND + 1))
                done
            done
            # Colorist
            for PCT in "${COLORIST_PERCENTAGES[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    # RGB direct
                    DS_EXPECTED=$((DS_EXPECTED + 1))
                    [ -f "${TRAINING_DIR}/${DATASET}-${CLASSIFIER}-color_transfer-rgb-direct-mean_std-${PCT}percent-seed${SEED}.pth" ] && DS_FOUND=$((DS_FOUND + 1))
                    # LAB direct
                    DS_EXPECTED=$((DS_EXPECTED + 1))
                    [ -f "${TRAINING_DIR}/${DATASET}-${CLASSIFIER}-color_transfer-lab-direct-mean_std-${PCT}percent-seed${SEED}.pth" ] && DS_FOUND=$((DS_FOUND + 1))
                    # LAB regional
                    DS_EXPECTED=$((DS_EXPECTED + 1))
                    [ -f "${TRAINING_DIR}/${DATASET}-${CLASSIFIER}-color_transfer-lab-regional-mean_std-${PCT}percent-sw02-seed${SEED}.pth" ] && DS_FOUND=$((DS_FOUND + 1))
                done
            done
            # Color Transfer
            for METHOD in "${COLOR_TRANSFER_METHODS[@]}"; do
                for PCT in "${COLOR_TRANSFER_PERCENTAGES[@]}"; do
                    for SEED in "${SEEDS[@]}"; do
                        DS_EXPECTED=$((DS_EXPECTED + 1))
                        [ -f "${TRAINING_DIR}/${DATASET}-${CLASSIFIER}-color_transfer-${METHOD}-${PCT}percent-seed${SEED}.pth" ] && DS_FOUND=$((DS_FOUND + 1))
                    done
                done
            done
            # SDG
            for METHOD in "${SDG_METHODS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    DS_EXPECTED=$((DS_EXPECTED + 1))
                    [ -f "${TRAINING_DIR}/${DATASET}-${CLASSIFIER}-${METHOD}-seed${SEED}.pth" ] && DS_FOUND=$((DS_FOUND + 1))
                done
            done
        done
        
        DS_MISSING=$((DS_EXPECTED - DS_FOUND))
        if [ $DS_MISSING -eq 0 ]; then
            printf "  ${GREEN}✓${NC} %-45s %d/%d (complete)\n" "$DATASET" "$DS_FOUND" "$DS_EXPECTED"
        else
            printf "  ${RED}✗${NC} %-45s %d/%d (${RED}%d missing${NC})\n" "$DATASET" "$DS_FOUND" "$DS_EXPECTED" "$DS_MISSING"
        fi
    done

fi


# ============================================================================
# GRAND SUMMARY
# ============================================================================

print_section_header "GRAND SUMMARY"

echo ""
echo -e "  ${BOLD}Pretraining Weights:${NC}"
PRETRAIN_TOTAL=$((${#PRETRAINING_DATASETS[@]} * ${#STYLE_TRANSFER_METHODS[@]}))
echo -e "    Expected: $PRETRAIN_TOTAL"
if [ -d "$PRETRAINING_DIR" ]; then
    echo -e "    Found:    $SECTION_FOUND"
    echo -e "    Missing:  $SECTION_MISSING"
else
    echo -e "    ${RED}Directory not found${NC}"
fi

echo ""
echo -e "  ${BOLD}Training Weights:${NC}"
if [ -d "$TRAINING_DIR" ]; then
    TRAINING_TOTAL_EXPECTED=$((BASELINE_EXPECTED + DB_EXPECTED + COLORIST_EXPECTED + CT_EXPECTED + SDG_EXPECTED))
    TRAINING_TOTAL_FOUND=$((BASELINE_FOUND + DB_FOUND + COLORIST_FOUND + CT_FOUND + SDG_FOUND))
    TRAINING_TOTAL_MISSING=$((TRAINING_TOTAL_EXPECTED - TRAINING_TOTAL_FOUND))
    
    printf "    %-30s %6d expected | %6d found | %6d missing\n" "Baseline Augmentations:" $BASELINE_EXPECTED $BASELINE_FOUND $BASELINE_MISSING
    printf "    %-30s %6d expected | %6d found | %6d missing\n" "DomainBed Methods:" $DB_EXPECTED $DB_FOUND $DB_MISSING
    printf "    %-30s %6d expected | %6d found | %6d missing\n" "Colorist Methods:" $COLORIST_EXPECTED $COLORIST_FOUND $COLORIST_MISSING
    printf "    %-30s %6d expected | %6d found | %6d missing\n" "Color Transfer Methods:" $CT_EXPECTED $CT_FOUND $CT_MISSING
    printf "    %-30s %6d expected | %6d found | %6d missing\n" "SDG Methods:" $SDG_EXPECTED $SDG_FOUND $SDG_MISSING
    echo "    -----------------------------------------------------------------------"
    printf "    %-30s %6d expected | %6d found | %6d missing\n" "Training Total:" $TRAINING_TOTAL_EXPECTED $TRAINING_TOTAL_FOUND $TRAINING_TOTAL_MISSING
else
    echo -e "    ${RED}Directory not found${NC}"
fi

echo ""
echo -e "  ${BOLD}Overall:${NC}"
echo -e "    Total Expected: $TOTAL_EXPECTED"
echo -e "    Total Found:    $TOTAL_FOUND"
echo -e "    Total Missing:  $TOTAL_MISSING"

if [ $TOTAL_MISSING -eq 0 ]; then
    echo ""
    echo -e "  ${GREEN}${BOLD}✓ ALL MODEL WEIGHTS ARE PRESENT!${NC}"
else
    COMPLETENESS=$(awk "BEGIN {printf \"%.1f\", ($TOTAL_FOUND / $TOTAL_EXPECTED) * 100}")
    echo ""
    echo -e "  ${RED}${BOLD}✗ ${TOTAL_MISSING} MODEL WEIGHTS ARE MISSING (${COMPLETENESS}% complete)${NC}"
fi

echo ""
echo -e "${CYAN}========================================================================${NC}"
echo -e "  Check completed at $(date)"
echo -e "${CYAN}========================================================================${NC}"
