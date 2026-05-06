#!/bin/bash
# =============================================================================
# V1-Infer: Pairwise Self-Verification — Math (verbose, 16 positional args)
# =============================================================================
#
# Usage:
#   ./eval/scripts/run_e2e_pairwise_math.sh \
#       MODEL_PATH MODEL_DIR_NAME_OVERRIDE DATASET_NAME START_IDX TOTAL_SAMPLES \
#       BUDGET_MULTIPLIER USE_GPTOSS REASONING_EFFORT TEMPERATURE LOAD_CACHE \
#       SEED MAX_WINDOW TAU N_PASSES FLEXIBLE_THINK GENERATIONS_PATH
#
# =============================================================================

set -e
ulimit -n 10000

export PYTHONPATH=$(cd "$(dirname "$0")/../.." && pwd)
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1

# ── Positional arguments (16) ──
MODEL_PATH=${1:-"openai/gpt-oss-20b"}
MODEL_DIR_NAME_OVERRIDE=${2:-""}
DATASET_NAME=${3:-"aime_2025"}
START_IDX=${4:-0}
TOTAL_SAMPLES=${5:--1}
BUDGET_MULTIPLIER=${6:-"3.0"}
USE_GPTOSS=${7:-false}
REASONING_EFFORT=${8:-"medium"}
TEMPERATURE=${9:-"1.0"}
LOAD_CACHE=${10:-false}
SEED=${11:-1234}
MAX_WINDOW=${12:-8}
TAU=${13:-"0.1"}
N_PASSES=${14:-16}
FLEXIBLE_THINK=${15:-false}
GENERATIONS_PATH=${16:-""}

# ── Fixed parameters ──
TOP_P=0.95
TOP_K=-1
MAX_LENGTH=32768

# ── Auto-detect model settings ──
case "${MODEL_PATH}" in
    *gpt-oss-20b*)
        TP_SIZE=2; DP_SIZE=1; CUDA_GRAPH_MAX_BS=256
        ;;
    *gpt-oss-120b*)
        TP_SIZE=8; DP_SIZE=1; CUDA_GRAPH_MAX_BS=128
        ;;
    *Qwen3-4B-Instruct*|*Qwen3-4B-Thinking*)
        TP_SIZE=1; DP_SIZE=1; CUDA_GRAPH_MAX_BS=1024
        ;;
    *)
        TP_SIZE=1; DP_SIZE=1; CUDA_GRAPH_MAX_BS=256
        echo "WARNING: Unknown model '${MODEL_PATH}'. Using default settings."
        ;;
esac

# ── Auto-detect GPU count and adjust DP_SIZE ──
GPU_COUNT=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
if [ "${GPU_COUNT}" -gt 0 ] 2>/dev/null; then
    AVAILABLE_DP=$((GPU_COUNT / TP_SIZE))
    if [ "${AVAILABLE_DP}" -ne "${DP_SIZE}" ] && [ "${AVAILABLE_DP}" -gt 0 ]; then
        echo "Adjusting DP_SIZE: ${DP_SIZE} -> ${AVAILABLE_DP} (${GPU_COUNT} GPUs available, TP=${TP_SIZE})"
        DP_SIZE=${AVAILABLE_DP}
    fi
fi

# ── Auto-detect dataset path and keys ──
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
    *)
        echo "ERROR: Unsupported dataset: ${DATASET_NAME}"
        echo "Supported: aime_2025, hmmt_feb_2025"
        exit 1
        ;;
esac

# Auto-download from HuggingFace if file is missing or is an LFS pointer (< 10KB)
if [ ! -f "${DATA_PATH}" ] || [ "$(wc -c < "${DATA_PATH}" 2>/dev/null)" -lt 10000 ]; then
    FNAME=$(basename "${DATA_PATH}")
    echo "Downloading ${FNAME} from HuggingFace (harman/v1-verification-datasets)..."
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
BUDGET_PARSED=$(echo ${BUDGET_MULTIPLIER} | sed 's/\./_/g')
OUTPUT_DIR="./results/${MODEL_DIR_NAME}/${DATASET_NAME}_n${N_PASSES}_budget${BUDGET_PARSED}_seed${SEED}/"
mkdir -p ${OUTPUT_DIR}

# ── Print configuration ──
echo "============================================"
echo "  V1-Infer: Math Evaluation (verbose)"
echo "============================================"
echo "Model:             ${MODEL_PATH}"
echo "Dataset:           ${DATASET_NAME}"
echo "N candidates:      ${N_PASSES}"
echo "Budget multiplier: ${BUDGET_MULTIPLIER}"
echo "Seed:              ${SEED}"
echo "Temperature:       ${TEMPERATURE}"
echo "Reasoning effort:  ${REASONING_EFFORT}"
echo "Use GPT-OSS:       ${USE_GPTOSS}"
echo "Load cache:        ${LOAD_CACHE}"
echo "Max window:        ${MAX_WINDOW}"
echo "Tau:               ${TAU}"
echo "Flexible think:    ${FLEXIBLE_THINK}"
echo "Generations path:  ${GENERATIONS_PATH:-'(generate fresh)'}"
echo "Start idx:         ${START_IDX}"
echo "Total samples:     ${TOTAL_SAMPLES}"
echo "Output:            ${OUTPUT_DIR}"
echo "TP/DP:             ${TP_SIZE}/${DP_SIZE}"
echo "============================================"

# ── Build Hydra overrides ──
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
    rollout.temperature=${TEMPERATURE} \
    rollout.response_length=${MAX_LENGTH} \
    rollout.top_k=${TOP_K} \
    rollout.top_p=${TOP_P} \
    rollout.enable_thinking=true \
    rollout.seed=${SEED} \
    rollout.reasoning_effort=${REASONING_EFFORT} \
    rollout.load_cache=${LOAD_CACHE} \
    verifier.code_only=false \
    verifier.swiss_budget_multiplier=${BUDGET_MULTIPLIER} \
    verifier.coverage_strategy=min_degree \
    verifier.min_degree=2 \
    +verifier.max_window=${MAX_WINDOW} \
    +verifier.tau=${TAU} \
    +rollout.flexible_think=${FLEXIBLE_THINK} \
    +rollout.seed_judge=${SEED} \
    ${EXTRA_ARGS}

echo ""
echo "============================================"
echo "  Evaluation complete!"
echo "  Results saved to: ${OUTPUT_DIR}"
echo "============================================"
