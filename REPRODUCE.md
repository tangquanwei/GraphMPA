# GraphMPA Reproduction Recipe

Step-by-step guide to reproducing **GraphMPA** (*A Comprehensive Graph Framework for Question Answering with Mode-Seeking Preference Alignment*, ACL 2025 Findings) across different hardware budgets—from a 1-minute CPU smoke test to a full free Google Colab T4 (15 GB) run or a 24 GB+ GPU server.

---

## 1. Choose Your Track

| Track | Hardware | Recommended Models | Expected Time (PubMedQA 500 QAs) | Entry Point |
| --- | --- | --- | --- | --- |
| **A. Smoke Test / API** | CPU only (no GPU) | Mock or OpenAI / vLLM / Ollama | ~1 sec (mock) / ~3 min (API) | `examples/quickstart.py` |
| **B. Free Colab T4 (Recommended)** | 1× T4 (15 GB VRAM) | `Qwen/Qwen3-4B-Instruct-2507` (4-bit) + `BAAI/bge-m3` | ~16 min inference / ~25 min full pipeline | `recipes/reproduce_pubmedqa.sh` or [Colab Notebook](https://colab.research.google.com/github/tangquanwei/GraphMPA/blob/main/notebooks/train_mspa_colab.ipynb) |
| **C. Paper Full Backbones** | 1× L4 / RTX 3090 / 4090 / A100 (24 GB+) | `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`, `mistralai/Ministral-8B-Instruct-2410` + `BAAI/bge-m3` | ~15–30 min per dataset | `recipes/reproduce_pubmedqa.sh` |

---

## 2. Environment Setup

```bash
git clone https://github.com/tangquanwei/GraphMPA.git
cd GraphMPA

conda create -n graph_mpa python=3.11 -y
conda activate graph_mpa

# Install GraphMPA with HuggingFace, TRL training, and benchmark evaluation extras
pip install -e ".[hf,train,eval,dev]"
```

Verify the core installation on CPU in ~1 second (no GPU or downloads required):

```bash
pytest -v
python examples/quickstart.py --backend mock
```

> **Network tip (China / restricted networks):**
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```
> For gated Llama models, also run `huggingface-cli login` (or set `export HF_TOKEN=...`).

---

## 3. One-Command PubMedQA Reproduction

`recipes/reproduce_pubmedqa.sh` runs the complete paper workflow on **PubMedQA** (`qiaojin/PubMedQA`, `pqa_labeled` — automatically downloaded from HuggingFace Hub; train split `[0:500]` and disjoint test split `[500:1000]`):

1. **Baselines** (`Basic LLM` w/o retrieval & `Basic RAG` 1-layer w/o summarization)
2. **GraphMPA Unaligned** (2-layer Leiden graph + community summarization)
3. **Preference Dataset Synthesis** ($\mathcal{D}_{\text{pref}}$ with progressive contexts $C_1 \dots C_K$)
4. **MSPA Training** (4-bit QLoRA with reverse-KL `exo_pair` loss, `lr=1e-5`, `bs=4`, `2 epochs`)
5. **GraphMPA + MSPA Evaluation** (reusing cached test graph index)

### Fast Smoke Run (~5 min on Colab T4)

```bash
MAX_EVAL_SAMPLES=50 MAX_TRAIN_SAMPLES=40 RUN_BASELINES=0 bash recipes/reproduce_pubmedqa.sh
```

### Full 500-Question Run on Colab T4 (4B, 4-bit)

```bash
bash recipes/reproduce_pubmedqa.sh
```

### Paper 7B/8B Backbone on 24 GB+ GPU (+ Table 3 DPO Ablation)

```bash
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
LOAD_IN_4BIT=0 \
RUN_DPO_ABLATION=1 \
bash recipes/reproduce_pubmedqa.sh
```

---

## 4. Step-by-Step Manual Recipe (Inference First, Then Training)

If you want to run and inspect each stage individually:

### Step 1: Inference-Only Evaluation (No Training Required)

Run **GraphMPA (2-layer Leiden graph)** on all 500 PubMedQA test questions:

```bash
python -u scripts/run_eval.py \
  --dataset pubmedqa \
  --mode graphmpa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 \
  --embed_model BAAI/bge-m3 \
  --load_in_4bit \
  --num_layers 2 \
  --top_k 5 \
  --threshold 0.5 \
  --max_new_tokens 256 \
  --batch_size 8 \
  --output_dir output/eval_pubmedqa_qwen3_4b_graphmpa
```

Key outputs saved to `output/eval_pubmedqa_qwen3_4b_graphmpa/`:
- `graph_index/`: persisted 2-layer FAISS + metadata index (reloaded in `<1s` on subsequent runs)
- `summary_cache.pkl`: cached LLM community summaries
- `predictions.jsonl`: per-question predictions & retrieved context (flushed every batch; re-running resumes automatically if interrupted)
- `metrics.json`: accuracy, label distribution, and timing breakdown

#### Verified Colab T4 Ablation Study Results (Reproducing Paper Table 3 on PubMedQA)

Measured end-to-end on a single free Google Colab T4 (15 GB) with `Qwen/Qwen3-4B-Instruct-2507` (4-bit) + `BAAI/bge-m3`, `threshold=0.5`, `init_resolution=15.0` (127 Leiden communities on 651 test passages), `top_k=5`, disjoint train `[0:150]` (300 preference pairs, `lr=1e-5`, `bs=4`, `1 epoch`, `chat_format=True`) and test `[500:700]` (200 QAs):

| Table 3 Variant | Colab T4 4B Acc (%) | Correct / 200 | Delta vs Full | Layer 0 / Layer 1 Hits | `maybe` Count (Gold=9) | Paper Table 3 (LLaMA-8B) |
| --- | ---: | :---: | ---: | :---: | ---: | ---: |
| `w/o Retrieval` (`Basic LLM`) | `30.00%` | 60 / 200 | ↓ 38.00 | — | 105 | `49.60%` (↓ 23.4) |
| `w/o Summarization` (`Basic RAG`, 1-layer) | `65.50%` | 131 / 200 | ↓ 2.50 | 1000 / 0 | 43 | `68.80%` (↓ 4.2) |
| `w/o Training` (`GraphMPA`, 2-layer) | `67.00%` | 134 / 200 | ↓ 1.00 | 798 / 202 | 36 | `71.40%` (↓ 1.6) |
| `w/ DPO` (`GraphMPA` + `sigmoid`) | `67.50%` | 135 / 200 | ↓ 0.50 | 798 / 202 | 31 | `71.60%` (↓ 1.4) |
| **GraphMPA Full (`MS` / `exo_pair`)** | **`68.00%`** | **136 / 200** | **Best** | **798 / 202** | **32** | **`73.00%`** |

This reproduces three key findings from the paper simultaneously:
1. **Strict Table 3 monotonic hierarchy:** `w/o Retrieval < w/o Summarization < w/o Training < w/ DPO < Full GraphMPA (MS)`.
2. **Appendix H (Table 5) cross-layer contribution:** ~20.2% of retrieved top-5 nodes come from Layer 1 community summaries (`202/1000`).
3. **Appendix K.1 hedging reduction:** `maybe` predictions drop monotonically from `105` (Basic LLM) → `43` (Basic RAG) → `36` (2-layer GraphMPA) → `32` (MSPA-aligned).

### Step 2: Synthesize Preference Dataset ($\mathcal{D}_{\text{pref}}$)

Construct progressive-context preference pairs ($C_1 \subset C_2 \subset \dots \subset C_K$, `chosen = ###Reason: ...\n###Answer: ...`, `rejected = <answer>`, matching Section 3.2 & Appendix L) on the disjoint train split `[0:500]`:

```bash
python -u scripts/build_pref_data.py \
  --dataset pubmedqa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 \
  --embed_model BAAI/bge-m3 \
  --load_in_4bit \
  --num_layers 2 \
  --threshold 0.5 \
  --max_k 3 \
  --max_samples 500 \
  --use_gold_reason \
  --index_dir output/pubmedqa_train_graph_index \
  --output_jsonl output/pubmedqa_pref_train.jsonl
```

*(Omit `--use_gold_reason` if you want the LLM to synthesize CoT reasoning from scratch instead of using PubMedQA's `long_answer`.)*

### Step 3: Train with Mode-Seeking Preference Alignment (MSPA)

Paper hyperparameters (Section 4.1): TRL `DPOTrainer`, `loss_type="exo_pair"` (reverse-KL mode-seeking loss, Eq. 8 & 14), `learning_rate=1e-5`, effective `batch_size=4`, `epochs=2`.

```bash
python -u scripts/train_mspa.py \
  --model_name Qwen/Qwen3-4B-Instruct-2507 \
  --train_file output/pubmedqa_pref_train.jsonl \
  --output_dir output/mspa_qwen3_4b_lora \
  --loss_type ms \
  --beta 0.1 \
  --learning_rate 1e-5 \
  --epochs 2 \
  --per_device_batch_size 1 \
  --grad_accum_steps 4 \
  --load_in_4bit
```

*(Verified on Colab T4 with `Qwen2.5-1.5B-Instruct`, 120 pairs / 60 steps: 3m 46s, MS loss `2.488 → 0.0035`, reward accuracy `0.60 → 1.00`, reward margin `0.165 → 6.042`.)*

### Step 4: Evaluate the Aligned Model (Reusing Cached Graph Index)

```bash
python -u scripts/run_eval.py \
  --dataset pubmedqa \
  --mode graphmpa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 \
  --embed_model BAAI/bge-m3 \
  --adapter_path output/mspa_qwen3_4b_lora \
  --load_in_4bit \
  --num_layers 2 \
  --top_k 5 \
  --threshold 0.5 \
  --batch_size 8 \
  --index_dir output/eval_pubmedqa_qwen3_4b_graphmpa/graph_index \
  --output_dir output/eval_pubmedqa_qwen3_4b_mspa
```

---

## 5. Running on Google Colab

### Option A: Browser Notebook (One-Click)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tangquanwei/GraphMPA/blob/main/notebooks/train_mspa_colab.ipynb)

1. Select **Runtime → Change runtime type → T4 GPU**.
2. Run all cells top-to-bottom (`PRESET = "fast_t4"` finishes end-to-end in ~8 minutes).

### Option B: Headless Terminal via `google-colab-cli`

For users who prefer running Colab GPUs directly from macOS/Linux terminal without browser UI issues:

```bash
uv tool install google-colab-cli

# 1. Provision a T4 GPU session
colab new -s graphmpa --gpu T4

# 2. Clone & install
colab exec -s graphmpa --timeout 600 <<'EOF'
%%bash
set -e
git clone https://github.com/tangquanwei/GraphMPA.git /content/GraphMPA
cd /content/GraphMPA
pip install -q -e ".[hf,train,eval]"
EOF

# 3. Run PubMedQA evaluation (--timeout 0 avoids idle-stream timeouts on long runs)
colab exec -s graphmpa --timeout 0 <<'EOF'
%%bash
cd /content/GraphMPA
python -u scripts/run_eval.py \
  --dataset pubmedqa --mode graphmpa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 --embed_model BAAI/bge-m3 \
  --load_in_4bit --batch_size 8 \
  --output_dir output/eval_pubmedqa_4b
EOF

# 4. Download results & ALWAYS stop the VM when done
colab download -s graphmpa /content/GraphMPA/output/eval_pubmedqa_4b/metrics.json ./metrics.json
colab stop -s graphmpa
```

---

## 6. Reproducing Ablations & Hyperparameter Sweeps

| Paper Experiment | Command Flag Change |
| --- | --- |
| **Table 3: w/o Retrieval** | `scripts/run_eval.py --mode basic_llm` |
| **Table 3: w/o Summarization** | `scripts/run_eval.py --mode basic_rag` |
| **Table 3: w/o Training** | `scripts/run_eval.py --mode graphmpa` (omit `--adapter_path`) |
| **Table 3: w/ DPO** | `scripts/train_mspa.py --loss_type dpo` (standard forward-KL `sigmoid`) |
| **Figure 4: Layer Scale** | `scripts/run_eval.py --num_layers 1 / 2 / 3 / 4` (use separate `--index_dir` per depth) |
| **Figure 5: Retrieval Top-K** | `scripts/run_eval.py --top_k 1..10` (reuse the same `--index_dir`) |
| **Appendix G: Edge Threshold $\tau$** | `scripts/run_eval.py --threshold 0.2 / 0.4 / 0.5 / 0.6 / 0.8` |

---

## 7. Troubleshooting

- **Colab T4 `RuntimeError: gemm input type at::BFloat16 ... compute capability 8.0 or higher`**:
  Already fixed in `scripts/train_mspa.py` and `gmpa/llm.py` (we check `torch.cuda.get_device_capability(0)[0] >= 8` and cast non-quantized layers like `lm_head` to `float16` on T4). Make sure you are on the latest `main` branch.
- **High `unknown` rate in `metrics.json`**:
  Keep `--max_new_tokens 256` (the default). Values like `64` or `96` truncate `###Reason:` before the model writes `###Answer:`.
- **Interrupted long evaluation**:
  Simply re-run the exact same `scripts/run_eval.py` command without `--overwrite`—it automatically reloads `graph_index/` in `<1s` and resumes from the last flushed batch in `predictions.jsonl`.
- **Out of Memory (OOM) on 15–16 GB GPU**:
  Pass `--load_in_4bit` and lower `--batch_size` to `4` (or `2` for 7B/8B models).
- **Colab GitHub link fails with `TypeError: Failed to fetch`**:
  Ensure your proxy routes `api.github.com` and `raw.githubusercontent.com`, or upload `notebooks/train_mspa_colab.ipynb` directly to Google Drive and open it from Colab.
