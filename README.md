<div align="center">

<img src="img/social_preview.png" alt="GraphMPA Banner" width="100%" />

# GraphMPA

### A Comprehensive Graph Framework for Question Answering with Mode-Seeking Preference Alignment

**Findings of ACL 2025**

[![ACL 2025 Findings](https://img.shields.io/badge/ACL%202025-Findings-1f6feb?style=flat-square)](https://aclanthology.org/2025.findings-acl.1108/)
[![arXiv](https://img.shields.io/badge/arXiv-2506.17951-b31b1b?style=flat-square)](https://arxiv.org/abs/2506.17951)
[![Project Page](https://img.shields.io/badge/Project-Page-0d9488?style=flat-square)](https://tangquanwei.github.io/GraphMPA/)
[![Open In Colab](https://img.shields.io/badge/Colab-Reproduce%20on%20T4-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/tangquanwei/GraphMPA/blob/main/notebooks/train_mspa_colab.ipynb)
[![CI](https://github.com/tangquanwei/GraphMPA/actions/workflows/ci.yml/badge.svg)](https://github.com/tangquanwei/GraphMPA/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

[**Highlights**](#-why-graphmpa) · [**Results**](#-experimental-results) · [**Quickstart**](#-1-minute-quickstart) · [**Interactive Demo**](#-interactive-web-demo-gradio--huggingface-spaces) · [**Reproduction Recipe**](REPRODUCE.md) · [**Citation**](#-citation)

</div>

---

## News

- **[2025-07]** Accepted to **Findings of ACL 2025** ([Paper](https://aclanthology.org/2025.findings-acl.1108/) | [arXiv](https://arxiv.org/abs/2506.17951) | [Interactive Project Page](https://tangquanwei.github.io/GraphMPA/)).
- **[Update]** Added end-to-end **Mode-Seeking Preference Alignment (MSPA)** training (`scripts/train_mspa.py`), one-click **Colab T4 reproduction notebook**, **OpenAI / vLLM / Ollama API** backend, graph index persistence (`rag.save` / `Rag.load`), and verified 5-row Table 3 ablation recipe ([REPRODUCE.md](REPRODUCE.md)).

---

## Why GraphMPA?

Standard RAG misses global cross-passage context, while entity-extraction GraphRAG methods rely heavily on expensive frontier models (e.g., GPT-4) and drop entity-free sentences. **GraphMPA** solves both with two lightweight, open-model-friendly modules:

1. **Summarization-based Hierarchical Graph (Section 3.1):** Builds a dense cosine-similarity graph over document chunks (no LLM entity extraction required), discovers tight semantic communities via **Leiden**, recursively summarizes communities into higher-level abstract nodes, and performs unified cross-layer retrieval.
2. **Mode-Seeking Preference Alignment (MSPA, Section 3.2):** Auto-synthesizes progressive-context preference pairs $(q, C_k, y_w, y_l)$ using small open LLMs (4B–8B), then optimizes with **reverse-KL Mode-Seeking loss** (`exo_pair` in TRL) instead of mean-seeking DPO to sharpen answers onto the highest-quality reasoning mode.

| Method | Entity Extraction Needed? | Cross-Node Relations in Layer | Preference Alignment | Open 4B–8B Ready |
| --- | :---: | :---: | :---: | :---: |
| Standard RAG | No | No | None | Yes |
| RAPTOR | No | Tree only (no sibling edges) | None | Yes |
| GraphRAG / LightRAG | Yes (heavy LLM cost) | Entity-only (drops non-entity text) | None | Limited |
| Reward-RAG | No | No | Reward-driven retriever | Limited |
| **GraphMPA (Ours)** | **No (general similarity)** | **Full similarity graph + Leiden** | **Mode-Seeking (Reverse-KL)** | **Yes (4B–8B, 4-bit T4)** |

<div align="center">
  <img src="img/graphmpa.png" alt="GraphMPA Framework" width="92%" />
</div>

---

## Experimental Results

### 1. Main Benchmark Results (Paper Table 1)

Evaluated across 6 QA benchmarks: **QASPER** (ROUGE-F1), **QuALITY** & **RiddleSense** (Accuracy %), and **PubMedQA / MedQA / MedMCQA** (MIRAGE Accuracy %).

| Method | Backbone | QASPER | QuALITY | RiddleSense | PubMedQA | MedQA | MedMCQA |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| RAPTOR | LLaMA-3.1-8B | 0.3657 | 45.62 | 49.66 | 58.40 | 53.10 | 50.84 |
| LightRAG | LLaMA-3.1-8B | 0.3585 | 45.82 | 50.83 | 49.00 | 45.18 | 50.91 |
| Reward-RAG | GPT-3.5-turbo | — | — | — | 69.20 | 59.20 | 52.40 |
| Reward-RAG | GPT-4-0613 | — | — | — | 70.80 | 64.50 | 57.40 |
| Basic LLM | LLaMA-3.1-8B | 0.1040 | 32.10 | 62.78 | 49.60 | 60.17 | 50.01 |
| Basic RAG | LLaMA-3.1-8B | 0.3599 | 41.73 | 60.24 | 68.80 | 57.34 | 50.35 |
| **GraphMPA (Ours)** | **LLaMA-3.1-8B** | **0.3775** | **47.05** | **73.65** | **73.00** | **66.54** | **64.28** |
| Basic LLM | Qwen2.5-7B | 0.0880 | 41.54 | 65.95 | 28.60 | 52.00 | 53.36 |
| Basic RAG | Qwen2.5-7B | 0.2654 | 47.32 | 65.95 | 50.67 | 50.82 | 55.15 |
| **GraphMPA (Ours)** | **Qwen2.5-7B** | **0.3734** | **47.64** | **71.79** | **71.92** | **61.96** | **57.61** |
| Basic LLM | Ministral-8B | 0.1135 | 35.32 | 59.39 | 47.40 | 54.28 | 58.07 |
| Basic RAG | Ministral-8B | 0.3228 | 43.64 | 64.29 | 66.80 | 56.64 | 63.93 |
| **GraphMPA (Ours)** | **Ministral-8B** | **0.3873** | **51.76** | **73.92** | **72.82** | **68.66** | **67.06** |

### 2. Verified Live Reproduction on Free Google Colab T4 (Table 3 Ablation)

Reproduced end-to-end on a single **free Colab T4 (15 GB VRAM)** using lightweight 4-bit **`Qwen/Qwen3-4B-Instruct-2507`** + **`BAAI/bge-m3`** on **PubMedQA** (`qiaojin/PubMedQA`, disjoint train `[0:150]` → 300 preference pairs, test `[500:700]` → 200 QAs, `threshold=0.5`, `init_resolution=15.0`, `top_k=5`):

| Table 3 Ablation Variant | Colab T4 4B Acc (%) | Correct / 200 | Delta vs Full | Layer 0 / Layer 1 Hits | `maybe` Count (Gold=9) | Paper Table 3 (LLaMA-8B) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `w/o Retrieval` (`Basic LLM`) | 30.00 | 60 / 200 | ↓ 38.00 | — | 105 | 49.60 (↓ 23.4) |
| `w/o Summarization` (`Basic RAG`, 1-layer) | 65.50 | 131 / 200 | ↓ 2.50 | 1000 / 0 | 43 | 68.80 (↓ 4.2) |
| `w/o Training` (`GraphMPA`, 2-layer) | 67.00 | 134 / 200 | ↓ 1.00 | 798 / 202 | 36 | 71.40 (↓ 1.6) |
| `w/ DPO` (`GraphMPA` + `sigmoid`) | 67.50 | 135 / 200 | ↓ 0.50 | 798 / 202 | 31 | 71.60 (↓ 1.4) |
| **GraphMPA Full (`MS` / `exo_pair`)** | **68.00** | **136 / 200** | **Best** | **798 / 202** | **32** | **73.00** |

> All three paper findings hold cleanly on a 4B quantized model:
> 1. Strict monotonic Table 3 ordering: `w/o Retrieval < w/o Summarization < w/o Training < w/ DPO < Full GraphMPA (MS)`.
> 2. Appendix H cross-layer synergy: **20.2%** of top-5 retrieved nodes (`202/1000`) come from Layer 1 community summaries.
> 3. Appendix K.1 reduced hedging: uncertain `maybe` responses drop from `105 → 43 → 36 → 32` while `yes` predictions (`122`) match ground truth (`122`).
>
> One-command reproduction: `bash recipes/reproduce_pubmedqa.sh` — see **[REPRODUCE.md](REPRODUCE.md)** for full details.

---

## Installation

Python 3.10+ (3.11 recommended).

```bash
git clone https://github.com/tangquanwei/GraphMPA.git
cd GraphMPA

# Recommended: core + HuggingFace models + MSPA training + evaluation
pip install -e ".[hf,train,eval]"

# Lightweight alternative: OpenAI / vLLM / Ollama API only (no local GPU needed)
pip install -e ".[openai]"
```

<details>
<summary>Alternative: Conda + <code>requirements.txt</code> / Network mirror tip</summary>

```bash
conda create --name graph_mpa python=3.11 -y
conda activate graph_mpa
pip install -r requirements.txt
pip install -e .
```

If downloading from HuggingFace Hub is slow in your region:
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

</details>

---

## 1-Minute Quickstart

### 1. Zero-GPU Smoke Test (~1 second)

```bash
python examples/quickstart.py --backend mock
```

### 2. OpenAI-Compatible API (OpenAI / vLLM / Ollama / DeepSeek)

```bash
export OPENAI_API_KEY="your-api-key"
# Optional: export OPENAI_BASE_URL="http://localhost:8000/v1"
python examples/quickstart.py \
  --backend openai \
  --llm-model gpt-4o-mini \
  --embed-model text-embedding-3-small
```

### 3. Python API (Local HuggingFace Models + Index Persistence)

```python
from gmpa import HF_LLM, Rag, STEmbedder

# 1. Load Embedding & Language models (auto-downloaded from HuggingFace Hub)
embedder = STEmbedder("BAAI/bge-m3")  # auto-selects cuda / mps / cpu
llm = HF_LLM("Qwen/Qwen3-4B-Instruct-2507", device_map="auto", load_in_4bit=True)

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

# 3. Save & reload graph index without re-summarizing
rag.save("output/index/sample")
rag = Rag.load("output/index/sample", embedder=embedder, qa_llm=llm)

# 4. Cross-layer retrieval + reasoned answer
answer, context = rag.answer(
    "What is Shanghai known for and where is it located?",
    top_k=5,
    return_context=True,
)
print(answer)
```

---

## Interactive Web Demo (Gradio / HuggingFace Spaces)

Explore Leiden community clustering visually and compare **GraphMPA (cross-layer)** vs **Basic RAG (Layer 0 only)** side-by-side in your browser:

```bash
pip install -e ".[demo]"
python app.py
```

- Works immediately on CPU with **Instant Demo** mode (no GPU or API key required), or switch to **OpenAI-Compatible API** / **Local HuggingFace** inside the UI.
- Ready to deploy directly as a **HuggingFace Space** (Gradio SDK pointing to `app.py`).

---

## Reproduction & MSPA Training

- **Full Reproduction Recipe (CPU / Free Colab T4 / 24 GB+ GPU):** **[REPRODUCE.md](REPRODUCE.md)**
- **One-Command PubMedQA Ablation Pipeline:** `bash recipes/reproduce_pubmedqa.sh`
- **One-Click Google Colab Notebook (T4 15 GB):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tangquanwei/GraphMPA/blob/main/notebooks/train_mspa_colab.ipynb)

<details>
<summary>CLI Commands: Inference Evaluation, Preference Data Synthesis, and MSPA Training</summary>

```bash
# 1. Inference-only evaluation (basic_llm | basic_rag | graphmpa)
python -u scripts/run_eval.py \
  --dataset pubmedqa --mode graphmpa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 --embed_model BAAI/bge-m3 \
  --load_in_4bit --num_layers 2 --top_k 5 --threshold 0.5 --init_resolution 15.0 \
  --batch_size 8 --output_dir output/eval_pubmedqa_4b

# 2. Synthesize progressive-context preference dataset D_pref (Section 3.2 & Appendix L)
python -u scripts/build_pref_data.py \
  --dataset pubmedqa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 --embed_model BAAI/bge-m3 \
  --load_in_4bit --num_layers 2 --threshold 0.5 --init_resolution 15.0 \
  --max_k 2 --max_samples 150 --use_gold_reason \
  --output_jsonl output/pref_train.jsonl

# 3. Train MSPA LoRA adapter (reverse-KL `exo_pair`; pass `--loss_type dpo` for Table 3 DPO ablation)
python -u scripts/train_mspa.py \
  --model_name Qwen/Qwen3-4B-Instruct-2507 \
  --train_file output/pref_train.jsonl \
  --output_dir output/mspa_lora \
  --loss_type ms --beta 0.1 --learning_rate 1e-5 --epochs 1 \
  --per_device_batch_size 1 --grad_accum_steps 4 --load_in_4bit

# 4. Evaluate MSPA-aligned LoRA (reuses cached graph_index in <1s)
python -u scripts/run_eval.py \
  --dataset pubmedqa --mode graphmpa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 --embed_model BAAI/bge-m3 \
  --adapter_path output/mspa_lora --load_in_4bit \
  --num_layers 2 --top_k 5 --threshold 0.5 --init_resolution 15.0 \
  --batch_size 8 --index_dir output/eval_pubmedqa_4b/graph_index \
  --output_dir output/eval_pubmedqa_4b_mspa
```

</details>

<details>
<summary>Datasets (Table 2), Environment Variables, and Repository Structure</summary>

Configure optional local dataset/model paths without editing code:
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

```text
GraphMPA/
├── gmpa/
│   ├── rag.py                  # Hierarchical Rag (build, retrieve, answer, save/load)
│   ├── db.py                   # FAISSDB + Leiden / Louvain community graph construction
│   ├── embed.py                # STEmbedder, BgeM3Embedder, OpenAIEmbedder
│   ├── llm.py                  # HF_LLM (batched / 4-bit / LoRA), MistralLLM, OpenAILLM
│   ├── preference.py           # Progressive-context D_pref builder & reverse-KL MS loss
│   ├── text_splitter.py        # English token splitter & ChineseRecursiveTextSplitter
│   └── utils.py                # Device detection (NPU/CUDA/MPS/CPU) & serialization
├── app.py                      # Interactive Gradio + Plotly web demo (HF Spaces ready)
├── img/
│   ├── graphmpa.png            # Framework architecture diagram
│   └── social_preview.png      # 1280x640 GitHub Social Preview banner
├── REPRODUCE.md                # Full reproduction recipe (CPU / Colab T4 / 24GB+ GPU)
├── recipes/
│   └── reproduce_pubmedqa.sh   # One-command Table 3 PubMedQA reproduction script
├── scripts/
│   ├── run_eval.py             # Benchmark evaluation with graph cache & resume
│   ├── build_pref_data.py      # Preference dataset synthesis CLI
│   └── train_mspa.py           # TRL MSPA (`exo_pair`) & DPO (`sigmoid`) LoRA trainer
├── notebooks/
│   └── train_mspa_colab.ipynb  # Google Colab T4 reproduction notebook
├── examples/
│   └── quickstart.py           # 1-minute quickstart (mock / OpenAI API / HuggingFace)
├── tests/
│   └── test_gmpa.py            # CPU-only unit tests (run `pytest -v`)
└── util.py                     # Dataset & model registry helpers
```

</details>

---

## Contributing & Testing

Contributions, bug reports, and new benchmark adapters are warmly welcomed! Run the CPU-only test suite before opening a PR:

```bash
pip install -e ".[dev]"
pytest -v
```

## Citation

If you find our paper or this repository helpful, please consider starring the repo and citing our work:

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
    ISBN = "979-8-89176-256-5"
}
```
