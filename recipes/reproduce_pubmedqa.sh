#!/usr/bin/env bash
# End-to-end GraphMPA Reproduction Recipe on PubMedQA
#
# Default configuration fits comfortably on a free Google Colab T4 (15 GB VRAM)
# using 4-bit Qwen3-4B-Instruct-2507 + BAAI/bge-m3.
#
# Quick 50-sample smoke run (~5 min on T4):
#   MAX_EVAL_SAMPLES=50 MAX_TRAIN_SAMPLES=40 bash recipes/reproduce_pubmedqa.sh
#
# Full 500-sample reproduction on T4:
#   bash recipes/reproduce_pubmedqa.sh
#
# Paper 7B/8B backbone on a 24 GB+ GPU:
#   LLM_MODEL=Qwen/Qwen2.5-7B-Instruct LOAD_IN_4BIT=0 bash recipes/reproduce_pubmedqa.sh
#
# Include Table 3 DPO ablation baseline:
#   RUN_DPO_ABLATION=1 bash recipes/reproduce_pubmedqa.sh

set -euo pipefail

LLM_MODEL="${LLM_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
EMBED_MODEL="${EMBED_MODEL:-BAAI/bge-m3}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
TOP_K="${TOP_K:-5}"
NUM_LAYERS="${NUM_LAYERS:-2}"
THRESHOLD="${THRESHOLD:-0.5}"
INIT_RESOLUTION="${INIT_RESOLUTION:-15.0}"
EPOCHS="${EPOCHS:-1}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-200}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-150}"
MAX_PREF_K="${MAX_PREF_K:-2}"
RUN_BASELINES="${RUN_BASELINES:-1}"
RUN_DPO_ABLATION="${RUN_DPO_ABLATION:-1}"
WORK_DIR="${WORK_DIR:-output/recipe_pubmedqa}"

QUANT_FLAG=""
if [[ "${LOAD_IN_4BIT}" == "1" ]]; then
  QUANT_FLAG="--load_in_4bit"
fi

echo "============================================================"
echo " GraphMPA Reproduction Recipe (PubMedQA)"
echo "   LLM_MODEL         = ${LLM_MODEL}"
echo "   EMBED_MODEL       = ${EMBED_MODEL}"
echo "   LOAD_IN_4BIT      = ${LOAD_IN_4BIT}"
echo "   NUM_LAYERS        = ${NUM_LAYERS} | TOP_K = ${TOP_K} | THRESHOLD = ${THRESHOLD}"
echo "   MAX_TRAIN_SAMPLES = ${MAX_TRAIN_SAMPLES} | MAX_EVAL_SAMPLES = ${MAX_EVAL_SAMPLES}"
echo "   WORK_DIR          = ${WORK_DIR}"
echo "============================================================"

# 1. Optional baselines: Basic LLM (w/o Retrieval) & Basic RAG (1-layer, w/o Summarization)
if [[ "${RUN_BASELINES}" == "1" ]]; then
  echo "[Step 1a/5] Evaluating Basic LLM (w/o Retrieval)..."
  python -u scripts/run_eval.py \
    --dataset pubmedqa \
    --mode basic_llm \
    --llm_model "${LLM_MODEL}" \
    --embed_model "${EMBED_MODEL}" \
    ${QUANT_FLAG} \
    --batch_size "${BATCH_SIZE}" \
    --max_samples "${MAX_EVAL_SAMPLES}" \
    --output_dir "${WORK_DIR}/eval_basic_llm"

  echo "[Step 1b/5] Evaluating Basic RAG (1-layer, w/o Summarization)..."
  python -u scripts/run_eval.py \
    --dataset pubmedqa \
    --mode basic_rag \
    --llm_model "${LLM_MODEL}" \
    --embed_model "${EMBED_MODEL}" \
    ${QUANT_FLAG} \
    --top_k "${TOP_K}" \
    --batch_size "${BATCH_SIZE}" \
    --max_samples "${MAX_EVAL_SAMPLES}" \
    --output_dir "${WORK_DIR}/eval_basic_rag"
fi

# 2. GraphMPA unaligned (2-layer Leiden graph + community summarization)
echo "[Step 2/5] Evaluating GraphMPA (unaligned, ${NUM_LAYERS} layers)..."
python -u scripts/run_eval.py \
  --dataset pubmedqa \
  --mode graphmpa \
  --llm_model "${LLM_MODEL}" \
  --embed_model "${EMBED_MODEL}" \
  ${QUANT_FLAG} \
  --num_layers "${NUM_LAYERS}" \
  --top_k "${TOP_K}" \
  --threshold "${THRESHOLD}" \
  --init_resolution "${INIT_RESOLUTION}" \
  --batch_size "${BATCH_SIZE}" \
  --max_samples "${MAX_EVAL_SAMPLES}" \
  --index_dir "${WORK_DIR}/test_graph_index" \
  --output_dir "${WORK_DIR}/eval_graphmpa_unaligned"

# 3. Synthesize progressive-context preference dataset D_pref on disjoint train split [0:500]
echo "[Step 3/5] Building Mode-Seeking preference dataset D_pref..."
python -u scripts/build_pref_data.py \
  --dataset pubmedqa \
  --llm_model "${LLM_MODEL}" \
  --embed_model "${EMBED_MODEL}" \
  ${QUANT_FLAG} \
  --num_layers "${NUM_LAYERS}" \
  --threshold "${THRESHOLD}" \
  --init_resolution "${INIT_RESOLUTION}" \
  --max_k "${MAX_PREF_K}" \
  --max_samples "${MAX_TRAIN_SAMPLES}" \
  --use_gold_reason \
  --index_dir "${WORK_DIR}/train_graph_index" \
  --output_jsonl "${WORK_DIR}/pref_train.jsonl"

# 4. Mode-Seeking Preference Alignment (MSPA: reverse-KL / exo_pair, paper lr=1e-5, bs=4)
echo "[Step 4/5] Training MSPA LoRA adapter (loss_type=ms / exo_pair)..."
python -u scripts/train_mspa.py \
  --model_name "${LLM_MODEL}" \
  --train_file "${WORK_DIR}/pref_train.jsonl" \
  --output_dir "${WORK_DIR}/mspa_lora" \
  --loss_type ms \
  --beta 0.1 \
  --learning_rate 1e-5 \
  --epochs "${EPOCHS}" \
  --per_device_batch_size 1 \
  --grad_accum_steps 4 \
  ${QUANT_FLAG}

# 5. Evaluate aligned GraphMPA + MSPA LoRA (reusing cached test_graph_index)
echo "[Step 5/5] Evaluating GraphMPA + MSPA LoRA..."
python -u scripts/run_eval.py \
  --dataset pubmedqa \
  --mode graphmpa \
  --llm_model "${LLM_MODEL}" \
  --embed_model "${EMBED_MODEL}" \
  --adapter_path "${WORK_DIR}/mspa_lora" \
  ${QUANT_FLAG} \
  --num_layers "${NUM_LAYERS}" \
  --top_k "${TOP_K}" \
  --threshold "${THRESHOLD}" \
  --init_resolution "${INIT_RESOLUTION}" \
  --batch_size "${BATCH_SIZE}" \
  --max_samples "${MAX_EVAL_SAMPLES}" \
  --index_dir "${WORK_DIR}/test_graph_index" \
  --output_dir "${WORK_DIR}/eval_graphmpa_mspa"

# Optional Table 3 ablation: standard DPO (mean-seeking)
if [[ "${RUN_DPO_ABLATION}" == "1" ]]; then
  echo "[Ablation] Training & evaluating standard DPO baseline (loss_type=dpo)..."
  python -u scripts/train_mspa.py \
    --model_name "${LLM_MODEL}" \
    --train_file "${WORK_DIR}/pref_train.jsonl" \
    --output_dir "${WORK_DIR}/dpo_lora" \
    --loss_type dpo \
    --beta 0.1 \
    --learning_rate 1e-5 \
    --epochs "${EPOCHS}" \
    --per_device_batch_size 1 \
    --grad_accum_steps 4 \
    ${QUANT_FLAG}

  python -u scripts/run_eval.py \
    --dataset pubmedqa \
    --mode graphmpa \
    --llm_model "${LLM_MODEL}" \
    --embed_model "${EMBED_MODEL}" \
    --adapter_path "${WORK_DIR}/dpo_lora" \
    ${QUANT_FLAG} \
    --num_layers "${NUM_LAYERS}" \
    --top_k "${TOP_K}" \
    --threshold "${THRESHOLD}" \
    --init_resolution "${INIT_RESOLUTION}" \
    --batch_size "${BATCH_SIZE}" \
    --max_samples "${MAX_EVAL_SAMPLES}" \
    --index_dir "${WORK_DIR}/test_graph_index" \
    --output_dir "${WORK_DIR}/eval_graphmpa_dpo"
fi

echo ""
echo "============================================================"
echo " Reproduction Complete! Summary of metrics:"
echo "============================================================"
python - "${WORK_DIR}" <<'PY'
import json, sys
from pathlib import Path

work_dir = Path(sys.argv[1])
print(f"{'Run':<28} {'Acc (%)':>8} {'Correct/N':>11} {'Pred Distribution'}")
print("-" * 78)
for name in [
    "eval_basic_llm",
    "eval_basic_rag",
    "eval_graphmpa_unaligned",
    "eval_graphmpa_dpo",
    "eval_graphmpa_mspa",
]:
    mfile = work_dir / name / "metrics.json"
    if mfile.exists():
        m = json.loads(mfile.read_text(encoding="utf-8"))
        print(
            f"{name:<28} {m['accuracy']:>8.2f} "
            f"{m['correct']:>5}/{m['num_samples']:<5} "
            f"{m['pred_distribution']}"
        )
PY
