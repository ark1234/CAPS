#!/bin/bash
# =============================================================================
# CAPS: Cascaded Adaptive Pairwise Selection — Math Evaluation
# =============================================================================
#
# Usage:
#   ./eval/scripts/run_caps_math.sh \
#       MODEL_PATH MODEL_DIR_NAME_OVERRIDE DATASET_NAME START_IDX TOTAL_SAMPLES \
#       TEMPERATURE LOAD_CACHE SEED N_PASSES FLEXIBLE_THINK GENERATIONS_PATH \
#       CAPS_VARIANT CAPS_FINALIST_COUNT CAPS_E2_FORMAT CAPS_ENABLE_DEDUP CAPS_ENABLE_EVIDENCE_CASCADE
#
# =============================================================================

set -e
ulimit -n 10000

export PYTHONPATH=$(cd "$(dirname "$0")/../.." && pwd)
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1

# ── Positional arguments ──
MODEL_PATH=${1:-"Qwen/Qwen3-14B"}
MODEL_DIR_NAME_OVERRIDE=${2:-""}
DATASET_NAME=${3:-"aime_2025"}
START_IDX=${4:-0}
TOTAL_SAMPLES=${5:--1}
TEMPERATURE=${6:-"1.0"}
LOAD_CACHE=${7:-false}
SEED=${8:-1234}
N_PASSES=${9:-16}
FLEXIBLE_THINK=${10:-false}
GENERATIONS_PATH=${11:-""}
CAPS_VARIANT=${12:-"caps"}
CAPS_FINALIST_COUNT=${13:-4}
CAPS_E2_FORMAT=${14:-"wlt"}
CAPS_ENABLE_DEDUP=${15:-true}
CAPS_ENABLE_EVIDENCE_CASCADE=${16:-true}

# ── Fixed parameters ──
TOP_P=0.95
TOP_K=-1
MAX_LENGTH=32768
TAU=0.1

# ── Auto-detect model settings ──
USE_GPTOSS=false
REASONING_EFFORT="default"
MAX_RUNNING_REQUESTS=64
case "${MODEL_PATH}" in
    *gpt-oss-20b*)
        TP_SIZE=1; DP_SIZE=8; CUDA_GRAPH_MAX_BS=256; MAX_RUNNING_REQUESTS=40
        USE_GPTOSS=true; REASONING_EFFORT="medium"
        ;;
    *gpt-oss-120b*)
        TP_SIZE=2; DP_SIZE=1; CUDA_GRAPH_MAX_BS=128; MAX_RUNNING_REQUESTS=40
        USE_GPTOSS=true; REASONING_EFFORT="medium"
        ;;
    *Qwen3-4B*)
        TP_SIZE=1; DP_SIZE=1; CUDA_GRAPH_MAX_BS=1024; MAX_RUNNING_REQUESTS=100
        ;;
    *Qwen3-14B*|*DeepCoder-14B*)
        TP_SIZE=1; DP_SIZE=1; CUDA_GRAPH_MAX_BS=256
        ;;
    *)
        TP_SIZE=1; DP_SIZE=1; CUDA_GRAPH_MAX_BS=256
        echo "WARNING: Unknown model '${MODEL_PATH}'. Using default settings."
        ;;
esac

# ── Auto-detect GPU count ──
GPU_COUNT=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
if [ "${GPU_COUNT}" -gt 0 ] 2>/dev/null; then
    AVAILABLE_DP=$((GPU_COUNT / TP_SIZE))
    if [ "${AVAILABLE_DP}" -ne "${DP_SIZE}" ] && [ "${AVAILABLE_DP}" -gt 0 ]; then
        echo "Adjusting DP_SIZE: ${DP_SIZE} -> ${AVAILABLE_DP} (${GPU_COUNT} GPUs, TP=${TP_SIZE})"
        DP_SIZE=${AVAILABLE_DP}
    fi
fi

# ── Auto-detect dataset path ──
case "${DATASET_NAME}" in
    aime_2025)
        DATA_PATH="data/aime_2025.parquet"
        PROMPT_KEY="prompt"
        REWARD_MODEL_KEY="reward_model"
        ;;
    hmmt_feb_2025)
        DATA_PATH="data/hmmt_feb_2025.parquet"
        PROMPT_KEY="prompt"
        REWARD_MODEL_KEY="reward_model"
        ;;
    math_500|math500)
        DATA_PATH="data/math_500.parquet"
        PROMPT_KEY="prompt"
        REWARD_MODEL_KEY="reward_model"
        DATASET_NAME="math_500"
        ;;
    *)
        echo "ERROR: Unsupported math dataset: ${DATASET_NAME}"
        echo "Supported: aime_2025, hmmt_feb_2025, math_500"
        exit 1
        ;;
esac

# Auto-download if missing
if [ ! -f "${DATA_PATH}" ] || [ "$(wc -c < "${DATA_PATH}" 2>/dev/null)" -lt 10000 ]; then
    FNAME=$(basename "${DATA_PATH}")
    echo "Downloading ${FNAME} from HuggingFace..."
    python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download('harman/v1-verification-datasets', '${FNAME}', repo_type='dataset', local_dir='data')
"
fi

# ── Output directory ──
if [ -n "${MODEL_DIR_NAME_OVERRIDE}" ]; then
    MODEL_DIR_NAME="${MODEL_DIR_NAME_OVERRIDE}"
else
    MODEL_DIR_NAME=$(basename ${MODEL_PATH})
fi
# Build ablation suffix to avoid directory collisions between ablation variants
ABLATION_SUFFIX=""
if [ "${CAPS_ENABLE_DEDUP}" = "false" ]; then
    ABLATION_SUFFIX="${ABLATION_SUFFIX}_nodedup"
fi
if [ "${CAPS_ENABLE_EVIDENCE_CASCADE}" = "false" ]; then
    ABLATION_SUFFIX="${ABLATION_SUFFIX}_nocascade"
fi
if [ "${CAPS_E2_FORMAT}" = "v1_rating" ]; then
    ABLATION_SUFFIX="${ABLATION_SUFFIX}_v1rating"
fi
OUTPUT_DIR="./results/${MODEL_DIR_NAME}/${DATASET_NAME}_n${N_PASSES}_${CAPS_VARIANT}_f${CAPS_FINALIST_COUNT}${ABLATION_SUFFIX}_seed${SEED}/"
mkdir -p ${OUTPUT_DIR}

# ── Print configuration ──
echo "============================================"
echo "  CAPS: Math Evaluation"
echo "============================================"
echo "Model:             ${MODEL_PATH}"
echo "Dataset:           ${DATASET_NAME}"
echo "N candidates:      ${N_PASSES}"
echo "CAPS variant:      ${CAPS_VARIANT}"
echo "Finalist count:    ${CAPS_FINALIST_COUNT}"
echo "E2 format:         ${CAPS_E2_FORMAT}"
echo "Enable dedup:      ${CAPS_ENABLE_DEDUP}"
echo "Enable ev. cascade:${CAPS_ENABLE_EVIDENCE_CASCADE}"
echo "Use GPT-OSS:       ${USE_GPTOSS}"
echo "Reasoning effort:  ${REASONING_EFFORT}"
echo "Seed:              ${SEED}"
echo "Temperature:       ${TEMPERATURE}"
echo "Generations path:  ${GENERATIONS_PATH:-'(generate fresh)'}"
echo "Output:            ${OUTPUT_DIR}"
echo "TP/DP:             ${TP_SIZE}/${DP_SIZE}"
echo "============================================"

# ── Build extra args ──
EXTRA_ARGS=""
if [ -n "${GENERATIONS_PATH}" ]; then
    EXTRA_ARGS="+data.generations_path=${GENERATIONS_PATH}"
fi

# ── Run evaluation ──
python3 eval/eval_e2e_pairwise.py \
    data.path="${DATA_PATH}" \
    data.output_path="${OUTPUT_DIR}" \
    data.n_samples=${N_PASSES} \
    data.math_mode=true \
    data.data_source=${DATASET_NAME} \
    data.prompt_key=${PROMPT_KEY} \
    data.reward_model_key=${REWARD_MODEL_KEY} \
    data.start_idx=${START_IDX} \
    data.total_samples=${TOTAL_SAMPLES} \
    data.num_workers=256 \
    model.path="${MODEL_PATH}" \
    model.model_name="${MODEL_PATH}" \
    model.use_sglang=true \
    model.use_gptoss=${USE_GPTOSS} \
    model.dp_size=${DP_SIZE} \
    model.tp_size=${TP_SIZE} \
    +model.cuda_graph_max_bs=${CUDA_GRAPH_MAX_BS} \
    +model.max_running_requests=${MAX_RUNNING_REQUESTS} \
    rollout.temperature=${TEMPERATURE} \
    rollout.response_length=${MAX_LENGTH} \
    rollout.top_k=${TOP_K} \
    rollout.top_p=${TOP_P} \
    rollout.enable_thinking=true \
    rollout.seed=${SEED} \
    rollout.reasoning_effort=${REASONING_EFFORT} \
    rollout.load_cache=${LOAD_CACHE} \
    verifier.code_only=false \
    verifier.swiss_budget_multiplier=3.0 \
    verifier.coverage_strategy=${CAPS_VARIANT} \
    verifier.min_degree=2 \
    ++verifier.tau=${TAU} \
    ++verifier.caps_finalist_count=${CAPS_FINALIST_COUNT} \
    ++verifier.caps_e2_format=${CAPS_E2_FORMAT} \
    ++verifier.caps_enable_dedup=${CAPS_ENABLE_DEDUP} \
    ++verifier.caps_enable_evidence_cascade=${CAPS_ENABLE_EVIDENCE_CASCADE} \
    ++verifier.caps_rescue_enabled=$([ "${CAPS_VARIANT}" = "caps_r" ] && echo "true" || echo "false") \
    ++verifier.caps_rescue_margin=0.2 \
    +rollout.flexible_think=${FLEXIBLE_THINK} \
    +rollout.seed_judge=${SEED} \
    ${EXTRA_ARGS}

echo ""
echo "============================================"
echo "  CAPS math evaluation complete!"
echo "  Results saved to: ${OUTPUT_DIR}"
echo "============================================"
