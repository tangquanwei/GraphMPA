# GraphMPA

[![ACL 2025 Findings](https://img.shields.io/badge/ACL%202025-Findings-blue)](https://aclanthology.org/2025.findings-acl.1108/)
[![arXiv](https://img.shields.io/badge/arXiv-2506.17951-b31b1b.svg)](https://arxiv.org/abs/2506.17951)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tangquanwei/GraphMPA/blob/main/notebooks/train_mspa_colab.ipynb)
[![Project Page](https://img.shields.io/badge/Project-Page-teal)](https://tangquanwei.github.io/GraphMPA/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](setup.py)

The official implementation of **GraphMPA**: *A Comprehensive Graph Framework for Question Answering with Mode-Seeking Preference Alignment* (Findings of ACL 2025).

> **Looking to reproduce the paper quickly?** Follow the end-to-end **[Reproduction Recipe (REPRODUCE.md)](REPRODUCE.md)** or run `bash recipes/reproduce_pubmedqa.sh` (verified on free Google Colab T4 15 GB GPU).

## Overview

Traditional RAG faces challenges in achieving global understanding across long/fragmented documents and aligning responses with human quality preferences. **GraphMPA** addresses both issues with a two-part framework:

1. **Summarization-based Hierarchical Graph (Section 3.1):** Splits documents into multi-granularity chunks, connects semantically similar nodes via cosine similarity above threshold $\tau$, groups nodes with Leiden community detection, and recursively summarizes each community into higher-level abstract nodes.
2. **Mode-Seeking Preference Alignment (Section 3.2):** Auto-synthesizes preference pairs $(x, y_w, y_l)$ using progressive context subsets $C_1 \subset C_2 \subset \dots \subset C_K$ and small-scale LLMs, then optimizes the policy with reverse-KL Mode-Seeking loss (`exo_pair` in TRL) instead of mean-seeking DPO.

![GraphMPA Framework](img/graphmpa.png)

---

## Installation

Python 3.10+ (3.11 recommended) is required.

```bash
git clone https://github.com/tangquanwei/GraphMPA.git
cd GraphMPA
```

### Option 1: Conda + Editable Install (Recommended)

```bash
conda create --name graph_mpa python=3.11 -y
conda activate graph_mpa

# Core + HuggingFace local models (Qwen / LLaMA / BGE-M3)
pip install -e ".[hf]"

# Or install with MSPA training dependencies (TRL + PEFT + bitsandbytes)
pip install -e ".[hf,train]"

# Or lightweight install for OpenAI / vLLM / Ollama API only (no local GPU needed)
pip install -e ".[openai]"
```

### Option 2: `requirements.txt`

```bash
pip install -r requirements.txt
pip install -e .
```

---

## 1-Minute Quickstart

### 1. Zero-GPU Smoke Test (verify installation in ~1 second)

```bash
python examples/quickstart.py --backend mock
```

### 2. Run with an OpenAI-Compatible API (OpenAI / vLLM / Ollama / DeepSeek — no local GPU needed)

```bash
export OPENAI_API_KEY="your-api-key"
# Optional: export OPENAI_BASE_URL="http://localhost:8000/v1"
python examples/quickstart.py \
  --backend openai \
  --llm-model gpt-4o-mini \
  --embed-model text-embedding-3-small
```

### 3. Run Locally with HuggingFace Models (Paper Default)

```python
from gmpa import HF_LLM, Rag, STEmbedder

# 1. Load Embedding & Language models (auto-downloaded from HuggingFace Hub)
embedder = STEmbedder("BAAI/bge-m3")  # auto-selects cuda / mps / cpu
llm = HF_LLM("Qwen/Qwen2.5-7B-Instruct", device_map="auto")

# 2. Build a 2-layer hierarchical graph
rag = Rag(embedder, llm)
with open("data/sample_cities.txt", encoding="utf-8") as f:
    text = f.read()

rag.build(
    document=text,
    community_algorithm="leiden",
    num_layers=2,
    threshold=0.5,
    top_k=10,
    chinese=False,  # Set True for Chinese documents
    enable_large_chunk_summary=True,
    normalize_embeddings=True,
    cache_file_name="output/cache/sample.pkl",
)

# 3. Save & reload the graph index without re-summarizing
rag.save("output/index/sample")
rag = Rag.load("output/index/sample", embedder=embedder, qa_llm=llm)

# 4. Retrieve across all layers and generate a reasoned answer
question = "What is Shanghai known for and where is it located?"
answer, context = rag.answer(question, top_k=5, return_context=True)
print(answer)
```

> **Tip (China / restricted networks):** Set `export HF_ENDPOINT=https://hf-mirror.com` before loading HuggingFace models.
>
> **Tip (Low VRAM < 16 GB):** Pass `load_in_4bit=True` to `HF_LLM(...)` or use a smaller model such as `Qwen/Qwen2.5-1.5B-Instruct` with `BAAI/bge-small-en-v1.5`.

---

## Benchmark Inference & Evaluation

Run end-to-end inference and evaluation on **PubMedQA** (`qiaojin/PubMedQA`, auto-downloaded from HuggingFace Hub) with automatic graph caching, batched generation, and batch-level checkpoint resume:

```bash
# Recommended lightweight 4B model (fits comfortably on free Colab T4 15GB)
python scripts/run_eval.py \
  --dataset pubmedqa \
  --mode graphmpa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 \
  --embed_model BAAI/bge-m3 \
  --load_in_4bit \
  --num_layers 2 \
  --top_k 5 \
  --threshold 0.5 \
  --batch_size 8 \
  --output_dir output/eval_pubmedqa_qwen3_4b
```

- Switch `--mode` between `basic_llm`, `basic_rag` (1 layer), and `graphmpa` (2 layers) to reproduce Table 1 / Table 3 comparisons.
- Pass `--adapter_path output/mspa-lora` to evaluate an MSPA-aligned LoRA checkpoint.
- Verified Table 3 ablation on Colab T4 (`Qwen/Qwen3-4B-Instruct-2507` 4-bit + `BAAI/bge-m3`, PubMedQA 200 held-out test QAs, `init_resolution=15.0`): **`w/o Retrieval` 30.00% → `w/o Summarization` 65.50% → `w/o Training` 67.00% → `w/ DPO` 67.50% → `GraphMPA Full (MS)` 68.00%** (see [REPRODUCE.md](REPRODUCE.md) for full details and one-command script).

---

## Reproducing Mode-Seeking Preference Alignment (MSPA)

### One-Click Google Colab (Free T4 GPU)

Click the badge below to reproduce the full pipeline—**hierarchical graph construction → preference dataset synthesis → 4-bit QLoRA MSPA training → evaluation**—directly on a free Google Colab T4 GPU (15 GB VRAM):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tangquanwei/GraphMPA/blob/main/notebooks/train_mspa_colab.ipynb)

### Local CLI Training

#### Step 1: Synthesize Preference Dataset ($\mathcal{D}_{\text{pref}}$)

Use `gmpa.build_preference_samples` to retrieve progressive contexts $C_1, \dots, C_K$ and construct TRL-ready JSONL records (`chosen`: `###Reason: ...\n###Answer: ...`, `rejected`: `<answer>`, matching Appendix L):

```python
from gmpa import build_preference_samples

qa_items = [
    {"question": "Does histologic chorioamnionitis correspond to clinical chorioamnionitis?", "answer": "yes"},
]
build_preference_samples(
    qa_items=qa_items,
    rag=rag,
    llm=llm,
    max_k=5,
    output_jsonl="output/pref_train.jsonl",
)
```

#### Step 2: Run MSPA Training (Reverse-KL / EXO)

Paper default hyperparameters (Section 4.1): `learning_rate=1e-5`, effective `batch_size=4`, `epochs=2`, `trl` `DPOTrainer` with `loss_type="exo_pair"`.

```bash
python scripts/train_mspa.py \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --train_file output/pref_train.jsonl \
  --output_dir output/mspa-qwen7b-lora \
  --loss_type ms \
  --beta 0.1 \
  --learning_rate 1e-5 \
  --epochs 2 \
  --per_device_batch_size 1 \
  --grad_accum_steps 4 \
  --load_in_4bit
```

To run the **DPO ablation baseline** (`w/ DPO` in Table 3), switch `--loss_type ms` to `--loss_type dpo`.

#### Step 3: Load the Aligned LoRA Adapter for Inference

```python
aligned_llm = HF_LLM(
    "Qwen/Qwen2.5-7B-Instruct",
    device_map="auto",
    adapter_path="output/mspa-qwen7b-lora",
    load_in_4bit=True,
)
rag = Rag.load("output/index/sample", embedder=embedder, qa_llm=aligned_llm)
print(rag.answer("Your question here"))
```

---

## Paper Experimental Settings Reference

| Parameter | Paper Default | Notes |
| --- | --- | --- |
| Backbones | `Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Ministral-8B-Instruct-2410` | Set via `HF_LLM` or `GRAPHMPA_MODEL_DIR` |
| Embedder | `BAAI/bge-m3` | Dense cosine similarity (`normalize_embeddings=True`) |
| Graph Layers (`num_layers`) | `2` | Optimal in Figure 4 (2–3 layers) |
| Edge Threshold ($\tau$) | `0.5` | Optimal in Appendix G (Figure 9) |
| Community Detection | `leiden` | `leidenalg.ModularityVertexPartition` |
| Retrieval Top-K (`top_k`) | `3`–`5` | Optimal in Figure 5 |
| Alignment Optimizer | TRL `exo_pair` (MS), `lr=1e-5`, `batch_size=4`, `epochs=2` | Implemented in `scripts/train_mspa.py` & `gmpa/preference.py` |

### Datasets (Table 2)

Configure dataset and optional local model directories with environment variables instead of editing source files:

```bash
export GRAPHMPA_DATA_DIR=/path/to/datasets
export GRAPHMPA_MODEL_DIR=/path/to/local/models  # optional; defaults to HuggingFace Hub IDs
```

| Dataset | Task Type | Metric | Source |
| --- | --- | --- | --- |
| QASPER | Generative QA | ROUGE-F1 | `allenai/qasper` |
| QuALITY | Long-Document Choice QA | Accuracy | [nyu-mll/quality](https://github.com/nyu-mll/quality) |
| RiddleSense | Commonsense Choice QA | Accuracy | `INK-USC/riddle_sense` |
| PubMedQA | Medical QA | MIRAGE Accuracy | `qiaojin/PubMedQA` |
| MedQA | Medical QA | MIRAGE Accuracy | [MedQA](https://github.com/jind11/MedQA) |
| MedMCQA | Medical QA | MIRAGE Accuracy | `openlifescienceai/medmcqa` |

---

## Running Tests (CPU Only)

```bash
pip install -e ".[dev]"
pytest -v
```

---

## Repository Structure

```text
GraphMPA/
├── gmpa/
│   ├── rag.py             # Hierarchical GraphMPA Rag class (build, retrieve, answer, save/load)
│   ├── db.py              # FAISSDB + Leiden / Louvain community graph construction
│   ├── embed.py           # STEmbedder, BgeM3Embedder, OpenAIEmbedder
│   ├── llm.py             # HF_LLM (with LoRA / 4-bit), MistralLLM, OpenAILLM
│   ├── preference.py      # MSPA preference dataset synthesis & reverse-KL loss (Eq. 8 & 14)
│   ├── text_splitter.py   # English token splitter & ChineseRecursiveTextSplitter
│   └── utils.py           # Device detection (NPU/CUDA/MPS/CPU) & serialization helpers
├── REPRODUCE.md           # Step-by-step reproduction recipe (CPU / Colab T4 / 24GB+ GPU)
├── recipes/
│   └── reproduce_pubmedqa.sh  # One-command end-to-end PubMedQA reproduction pipeline
├── scripts/
│   ├── run_eval.py        # Benchmark inference & evaluation (PubMedQA: basic_llm / basic_rag / graphmpa)
│   ├── build_pref_data.py # CLI to synthesize MSPA preference dataset D_pref
│   └── train_mspa.py      # CLI training script for MSPA (exo_pair) and DPO ablation
├── notebooks/
│   └── train_mspa_colab.ipynb  # End-to-end Google Colab T4 reproduction notebook
├── examples/
│   └── quickstart.py      # 1-minute quickstart (mock / OpenAI API / HuggingFace)
├── tests/
│   └── test_gmpa.py       # CPU-only unit tests (no GPU or network required)
├── data/
│   └── sample_cities.txt  # Lightweight sample text from Figure 1 / Appendix A
└── util.py                # Dataset & model registry helpers (env-var configurable)
```

---

## Contributing

GraphMPA is an open-source project, and contributions are warmly welcomed. Whether you're fixing bugs, implementing new features, or enhancing the documentation, your efforts are greatly appreciated.

## Citing

```bibtex
@inproceedings{tang-etal-2025-comprehensive,
    title = "A Comprehensive Graph Framework for Question Answering with Mode-Seeking Preference Alignment",
    author = "Tang, Quanwei  and
      Lee, Sophia Yat Mei  and
      Wu, Junshuang  and
      Zhang, Dong  and
      Li, Shoushan  and
      Cambria, Erik  and
      Zhou, Guodong",
    editor = "Che, Wanxiang  and
      Nabende, Joyce  and
      Shutova, Ekaterina  and
      Pilehvar, Mohammad Taher",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2025",
    month = jul,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-acl.1108/",
    doi = "10.18653/v1/2025.findings-acl.1108",
    pages = "21504--21523",
    ISBN = "979-8-89176-256-5",
    abstract = "Recent advancements in retrieval-augmented generation (RAG) have enhanced large language models in question answering by integrating external knowledge. However, challenges persist in achieving global understanding and aligning responses with human ethical and quality preferences. To address these issues, we propose GraphMPA, a comprehensive graph-based framework with mode-seeking preference alignment. Our approach constructs a hierarchical document graph using a general similarity measurement, mimicking human cognitive processes for information understanding and synthesis. Additionally, we introduce mode-seeking preference optimization to better align model outputs with human preferences through probability-matching constraints. Extensive experiments on six datasets demonstrate the effectiveness of our GraphMPA."
}
```

If you find our paper or this repository helpful, please consider citing our work – it's much appreciated! 😊
