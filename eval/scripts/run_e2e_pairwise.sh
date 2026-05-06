#!/bin/bash
# =============================================================================
# V1-Infer: Pairwise Self-Verification — Code (verbose, 19 positional args)
# =============================================================================
#
# Usage:
#   ./eval/scripts/run_e2e_pairwise.sh \
#       MODEL_PATH MODEL_DIR_NAME_OVERRIDE DATASET_NAME START_IDX TOTAL_SAMPLES \
#       BUDGET_MULTIPLIER CODE_PROMPT_TEMPLATE USE_GPTOSS REASONING_EFFORT \
#       TEMPERATURE LOAD_CACHE DATA_SOURCE SEED MAX_WINDOW TAU N_PASSES \
#       FLEXIBLE_THINK USE_SGLANG GENERATIONS_PATH
#
# =============================================================================

set -e
ulimit -n 10000

export PYTHONPATH=$(cd "$(dirname "$0")/../.." && pwd)
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1

# ── Positional arguments (19) ──
MODEL_PATH=${1:-"openai/gpt-oss-20b"}
MODEL_DIR_NAME_OVERRIDE=${2:-""}
DATASET_NAME=${3:-"test_livecodebench_v6"}
START_IDX=${4:-0}
TOTAL_SAMPLES=${5:--1}
BUDGET_MULTIPLIER=${6:-"3.0"}
CODE_PROMPT_TEMPLATE=${7:-"livecodebench_v6_prompt_default"}
USE_GPTOSS=${8:-false}
REASONING_EFFORT=${9:-"medium"}
TEMPERATURE=${10:-"0.6"}
LOAD_CACHE=${11:-false}
DATA_SOURCE=${12:-"livecodebench"}
SEED=${13:-1234}
MAX_WINDOW=${14:-8}
TAU=${15:-"0.1"}
N_PASSES=${16:-8}
FLEXIBLE_THINK=${17:-false}
USE_SGLANG=${18:-true}
GENERATIONS_PATH=${19:-""}

# ── Fixed parameters ──
TOP_P=0.95
TOP_K=-1
MAX_LENGTH=32768
COVERAGE_STRATEGY="min_degree"

# ── Auto-detect model settings ──
case "${MODEL_PATH}" in
    *gpt-oss-20b*)
        TP_SIZE=1; DP_SIZE=8; CUDA_GRAPH_MAX_BS=256; MAX_RUNNING_REQUESTS=40
        ;;
    *gpt-oss-120b*)
        TP_SIZE=2; DP_SIZE=1; CUDA_GRAPH_MAX_BS=128; MAX_RUNNING_REQUESTS=40
        ;;
    *Qwen3-4B-Instruct*)
        TP_SIZE=1; DP_SIZE=1; CUDA_GRAPH_MAX_BS=1024; MAX_RUNNING_REQUESTS=100
        ;;
    *)
        TP_SIZE=1; DP_SIZE=1; CUDA_GRAPH_MAX_BS=256; MAX_RUNNING_REQUESTS=64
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

# ── Auto-detect dataset path ──
case "${DATASET_NAME}" in
    test_livecodebench)
        DATA_PATH="data/${DATASET_NAME}.parquet"
        ;;
    test_livecodebench_v6)
        DATA_PATH="data/${DATASET_NAME}.parquet"
        ;;
    code_contests|test_code_contests)
        DATA_PATH="data/test_code_contests.parquet"
        ;;
    *)
        echo "ERROR: Unsupported dataset: ${DATASET_NAME}"
        echo "Supported: test_livecodebench, test_livecodebench_v6, code_contests"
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
echo "  V1-Infer: Code Evaluation (verbose)"
echo "============================================"
echo "Model:             ${MODEL_PATH}"
echo "Dataset:           ${DATASET_NAME}"
echo "N candidates:      ${N_PASSES}"
echo "Budget multiplier: ${BUDGET_MULTIPLIER}"
echo "Seed:              ${SEED}"
echo "Temperature:       ${TEMPERATURE}"
echo "Reasoning effort:  ${REASONING_EFFORT}"
echo "Prompt template:   ${CODE_PROMPT_TEMPLATE}"
echo "Use GPT-OSS:       ${USE_GPTOSS}"
echo "Use SGLang:        ${USE_SGLANG}"
echo "Load cache:        ${LOAD_CACHE}"
echo "Data source:       ${DATA_SOURCE}"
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
    data.math_mode=false \
    data.data_source=${DATA_SOURCE} \
    data.start_idx=${START_IDX} \
    data.total_samples=${TOTAL_SAMPLES} \
    data.num_workers=256 \
    model.path="${MODEL_PATH}" \
    model.model_name="${MODEL_PATH}" \
    model.use_sglang=${USE_SGLANG} \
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
    data.code_prompt_template=${CODE_PROMPT_TEMPLATE} \
    verifier.code_only=true \
    verifier.swiss_budget_multiplier=${BUDGET_MULTIPLIER} \
    verifier.coverage_strategy=${COVERAGE_STRATEGY} \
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
