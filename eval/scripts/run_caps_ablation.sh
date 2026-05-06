#!/bin/bash
# =============================================================================
# CAPS Ablation Suite — Run all ablation variants for a given benchmark
# =============================================================================
#
# Usage:
#   ./eval/scripts/run_caps_ablation.sh MODEL_PATH DATASET_NAME GENERATIONS_PATH [MATH_MODE]
#
# Runs:
#   1. CAPS-Core (full method)
#   2. -Dedup (caps_enable_dedup=false)
#   3. -Evidence cascade (caps_enable_evidence_cascade=false)
#   4. W/L/Tie vs V1 1-10 (caps_e2_format=v1_rating)
#   5. Finalist count sweep (top-2, top-4, top-6)
#   6. CAPS-R (rescue enabled)
# =============================================================================

set -e

MODEL_PATH=${1:-"Qwen/Qwen3-14B"}
DATASET_NAME=${2:-"test_livecodebench_v6"}
GENERATIONS_PATH=${3:-""}
MATH_MODE=${4:-"false"}
SEED=1234
N_PASSES=16

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

if [ "${MATH_MODE}" = "true" ]; then
    RUNNER="${SCRIPT_DIR}/run_caps_math.sh"
    TEMPERATURE="1.0"
else
    RUNNER="${SCRIPT_DIR}/run_caps_code.sh"
    TEMPERATURE="0.6"
fi

echo "=========================================="
echo "  CAPS Ablation Suite"
echo "  Model: ${MODEL_PATH}"
echo "  Dataset: ${DATASET_NAME}"
echo "  Math mode: ${MATH_MODE}"
echo "=========================================="

# Helper function for code runner
run_code_variant() {
    local LABEL=$1
    local VARIANT=$2
    local FINALIST=$3
    local E2_FORMAT=$4
    local DEDUP=$5
    local CASCADE=$6

    echo ""
    echo "--- Running ablation: ${LABEL} ---"
    if [ "${MATH_MODE}" = "true" ]; then
        ${RUNNER} \
            "${MODEL_PATH}" "" "${DATASET_NAME}" 0 -1 \
            "${TEMPERATURE}" false "${SEED}" ${N_PASSES} false "${GENERATIONS_PATH}" \
            "${VARIANT}" ${FINALIST} "${E2_FORMAT}" ${DEDUP} ${CASCADE}
    else
        ${RUNNER} \
            "${MODEL_PATH}" "" "${DATASET_NAME}" 0 -1 \
            "livecodebench_v6_prompt_instruct" "${TEMPERATURE}" false "livecodebench" "${SEED}" \
            ${N_PASSES} false true "${GENERATIONS_PATH}" \
            "${VARIANT}" ${FINALIST} "${E2_FORMAT}" ${DEDUP} ${CASCADE}
    fi
    echo "--- Done: ${LABEL} ---"
}

# 1. CAPS-Core (full method)
run_code_variant "CAPS-Core" "caps" 4 "wlt" true true

# 2. -Dedup
run_code_variant "CAPS-NoDedup" "caps" 4 "wlt" false true

# 3. -Evidence cascade
run_code_variant "CAPS-NoEvCascade" "caps" 4 "wlt" true false

# 4. V1 rating format
run_code_variant "CAPS-V1Rating" "caps" 4 "v1_rating" true true

# 5. Finalist count sweep
run_code_variant "CAPS-Finalist2" "caps" 2 "wlt" true true
run_code_variant "CAPS-Finalist6" "caps" 6 "wlt" true true

# 6. CAPS-R (rescue)
run_code_variant "CAPS-R" "caps_r" 4 "wlt" true true

echo ""
echo "=========================================="
echo "  Ablation suite complete!"
echo "=========================================="
