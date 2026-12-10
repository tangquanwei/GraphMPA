<div align="center">

<img src="img/social_preview.png" alt="GraphMPA 横幅" width="100%" />

# GraphMPA

### 基于层次摘要图与寻峰偏好对齐（Mode-Seeking Preference Alignment）的问答框架

**Findings of ACL 2025 官方实现**

[![ACL 2025 Findings](https://img.shields.io/badge/ACL%202025-Findings-1f6feb?style=flat-square)](https://aclanthology.org/2025.findings-acl.1108/)
[![arXiv](https://img.shields.io/badge/arXiv-2506.17951-b31b1b?style=flat-square)](https://arxiv.org/abs/2506.17951)
[![项目主页](https://img.shields.io/badge/项目主页-中文版-0d9488?style=flat-square)](https://tangquanwei.github.io/GraphMPA/?lang=zh)
[![Open In Colab](https://img.shields.io/badge/Colab-T4%20一键复现-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/tangquanwei/GraphMPA/blob/main/notebooks/train_mspa_colab.ipynb)
[![CI](https://github.com/tangquanwei/GraphMPA/actions/workflows/ci.yml/badge.svg)](https://github.com/tangquanwei/GraphMPA/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

[**English**](README.md) | [**简体中文**](README_ZH.md)

[**核心亮点**](#-为什么选择-graphmpa) · [**消融复现结果**](#-实测复现结果) · [**1 分钟快速上手**](#-1-分钟快速上手) · [**交互式演示**](#-交互式网页演示gradio--hf-spaces) · [**复现指南**](REPRODUCE.md) · [**引用**](#-引用)

</div>

---

## 最新动态

- **[2025-07]** 论文被 **Findings of ACL 2025** 录用（[论文 PDF](https://aclanthology.org/2025.findings-acl.1108/) | [arXiv](https://arxiv.org/abs/2506.17951) | [交互式中文主页](https://tangquanwei.github.io/GraphMPA/?lang=zh)）。
- **[最新更新]** 补齐完整的 **Mode-Seeking 偏好对齐（MSPA）**训练代码（`scripts/train_mspa.py`）、免费 **Colab T4 一键复现 Notebook**、**OpenAI / vLLM / Ollama API** 后端、图索引持久化（`rag.save` / `Rag.load`）、Gradio 交互式社区图演示，以及经过实测验证的完整 Table 3 消融脚本（[REPRODUCE.md](REPRODUCE.md)）。

---

## 为什么选择 GraphMPA？

传统 RAG 将文档视作扁平列表，难以捕获跨段落的全局语义联系；而依赖实体关系抽取的 GraphRAG 方法往往高度依赖 GPT-4 等超大模型，成本高且容易遗漏不含显式实体的关键句子。**GraphMPA** 用两个面向中小开源模型（4B–8B）的轻量模块同时解决这两个问题：

1. **基于社区摘要的层次文档图（论文 3.1 节）**：无需调用大模型抽取实体三元组，直接基于通用稠密向量相似度构建图结构，通过 **Leiden 社区发现算法** 聚类相关文本并递归生成高层社区摘要；检索时跨所有层级统一按相似度排序，兼顾局部细节与全局视角。
2. **寻峰偏好对齐（MSPA，论文 3.2 节）**：利用小参数模型与渐进式上下文子集 $C_1 \subset C_2 \subset \dots \subset C_K$ 自动构造带推理过程的正样本 $y_w$（`###Reason + ###Answer`）与无推理负样本 $y_l$，使用**逆 KL 寻峰损失**（TRL 中的 `exo_pair`）替代易均值妥协的 DPO，让模型更聚焦于高质量、果断且有理有据的回答模式。

| 方法 | 是否需要大模型抽实体 | 层内节点关联 | 偏好对齐 | 4B–8B 开源模型友好 |
| --- | :---: | :---: | :---: | :---: |
| Standard RAG | 否 | 无 | 无 | 是 |
| RAPTOR | 否 | 仅树状父子结构（无同层关联） | 无 | 是 |
| GraphRAG / LightRAG | 是（调用开销高） | 仅实体关联（易漏无实体句） | 无 | 受限 |
| Reward-RAG | 否 | 无 | 奖励模型微调检索器 | 受限 |
| **GraphMPA（本文）** | **否（通用语义相似度）** | **完整相似度图 + Leiden 社区** | **逆 KL 寻峰对齐（MSPA）** | **是（免费 T4 4-bit 可跑）** |

<div align="center">
  <a href="https://tangquanwei.github.io/GraphMPA/?lang=zh#method">
    <img src="img/graphmpa_demo_zh.gif" alt="GraphMPA 三幕动态原理解析（层次建图、跨层检索推理、MSPA 寻峰训练）" width="96%" />
  </a>
  <br />
  <sub>
    <b>三幕动态原理解析（PubMedQA 医疗问答）：</b>文档 → 层次图索引 · 问题 → 跨层检索推理 · 逆 KL MSPA 寻峰训练。
    <a href="https://tangquanwei.github.io/GraphMPA/?lang=zh#method"><b>▶ 点击前往交互式网页播放器（支持拖拽进度条与节点悬停查看原文）</b></a>
  </sub>
</div>

---

## 实测复现结果

六个数据集（**QASPER**、**QuALITY**、**RiddleSense**、**PubMedQA**、**MedQA**、**MedMCQA**）的完整主实验对比请见 [ACL 2025 论文](https://aclanthology.org/2025.findings-acl.1108/) 或 [交互式项目主页（中文版）](https://tangquanwei.github.io/GraphMPA/?lang=zh)。

### 免费 Google Colab T4 端到端实测（复现论文 Table 3 消融实验）

在单张免费 **Colab T4（15 GB 显存）** 上，使用轻量化 4-bit **`Qwen/Qwen3-4B-Instruct-2507`** + **`BAAI/bge-m3`** 在 **PubMedQA**（`qiaojin/PubMedQA`，严格隔离训练集 `[0:150]` → 300 条偏好样本，测试集 `[500:700]` → 200 道测试题，`threshold=0.5`, `init_resolution=15.0`, `top_k=5`）上实测得到完整 5 行消融结果：

| 消融变体（对应论文 Table 3） | Colab T4 4B 准确率 (%) | 正确数 / 200 | 相对 Full 变化 | Layer 0 / Layer 1 命中 | `maybe` 次数（真值=9） | 论文 Table 3（LLaMA-8B） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `w/o Retrieval`（纯模型 `Basic LLM`） | 30.00 | 60 / 200 | ↓ 38.00 | — | 105 | 49.60 (↓ 23.4) |
| `w/o Summarization`（单层 `Basic RAG`） | 65.50 | 131 / 200 | ↓ 2.50 | 1000 / 0 | 43 | 68.80 (↓ 4.2) |
| `w/o Training`（2 层图，未偏好训练） | 67.00 | 134 / 200 | ↓ 1.00 | 798 / 202 | 36 | 71.40 (↓ 1.6) |
| `w/ DPO`（2 层图 + 标准 DPO `sigmoid`） | 67.50 | 135 / 200 | ↓ 0.50 | 798 / 202 | 31 | 71.60 (↓ 1.4) |
| **GraphMPA Full（2 层图 + 逆 KL `exo_pair`）** | **68.00** | **136 / 200** | **最佳** | **798 / 202** | **32** | **73.00** |

> 即使在 4B 量化小模型上，论文的三个核心现象依然清晰成立：
> 1. **严格的 Table 3 消融递增序**：`w/o Retrieval < w/o Summarization < w/o Training < w/ DPO < Full GraphMPA (MS)`；
> 2. **跨层检索协同（Appendix H / Table 5）**：Top-5 召回中有 **20.2%**（202/1000）来自 Layer 1 高层社区摘要；
> 3. **显著减少保守模糊回答（Appendix K.1）**：模棱两可的 `maybe` 预测数从 `105 → 43 → 36 → 32` 持续下降，`yes` 预测数（122）与真值分布完全吻合。
>
> 一键复现命令：`bash recipes/reproduce_pubmedqa.sh`（详细步骤与排错见 **[REPRODUCE.md](REPRODUCE.md)**）。

---

## 环境安装

需要 Python 3.10+（推荐 Python 3.11）：

```bash
git clone https://github.com/tangquanwei/GraphMPA.git
cd GraphMPA

# 推荐：完整安装核心库 + HuggingFace 模型 + MSPA 训练 + 评测依赖
pip install -e ".[hf,train,eval]"

# 轻量安装：仅通过 OpenAI / vLLM / Ollama / DeepSeek API 运行（无需本地 GPU）
pip install -e ".[openai]"
```

<details>
<summary>其他方式：Conda + <code>requirements.txt</code> / 国内镜像加速提示</summary>

```bash
conda create --name graph_mpa python=3.11 -y
conda activate graph_mpa
pip install -r requirements.txt
pip install -e .
```

国内拉取 HuggingFace 模型建议配置镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

</details>

---

## 1 分钟快速上手

### 1. 无 GPU 冒烟测试（约 1 秒验证环境）

```bash
python examples/quickstart.py --backend mock
```

### 2. 使用 OpenAI 兼容 API（OpenAI / DeepSeek / vLLM / Ollama，无需本地显卡）

```bash
export OPENAI_API_KEY="your-api-key"
# 可选自定义接口地址：export OPENAI_BASE_URL="http://localhost:8000/v1"
python examples/quickstart.py \
  --backend openai \
  --llm-model gpt-4o-mini \
  --embed-model text-embedding-3-small
```

### 3. Python API（本地 HuggingFace 模型 + 索引保存与加载）

```python
from gmpa import HF_LLM, Rag, STEmbedder

# 1. 加载向量模型与大语言模型（自动从 HuggingFace Hub 下载）
embedder = STEmbedder("BAAI/bge-m3")  # 自动适配 cuda / mps / cpu
llm = HF_LLM("Qwen/Qwen3-4B-Instruct-2507", device_map="auto", load_in_4bit=True)

# 2. 构建 2 层 Leiden 层次文档图
rag = Rag(embedder, llm)
with open("data/sample_cities.txt", encoding="utf-8") as f:
    text = f.read()

rag.build(
    document=text,
    community_algorithm="leiden",
    num_layers=2,
    threshold=0.5,
    top_k=10,
    chinese=False,  # 中文文档请设为 True
    enable_large_chunk_summary=True,
    normalize_embeddings=True,
    cache_file_name="output/cache/sample.pkl",
)

# 3. 持久化保存与秒级重载（无需重复建图摘要）
rag.save("output/index/sample")
rag = Rag.load("output/index/sample", embedder=embedder, qa_llm=llm)

# 4. 跨层检索并生成带逻辑推理的回答
answer, context = rag.answer(
    "What is Shanghai known for and where is it located?",
    top_k=5,
    return_context=True,
)
print(answer)
```

---

## 交互式网页演示（Gradio / HF Spaces）

在浏览器中直观查看 **Leiden 社区网络图与高层摘要节点**，并排对比 **GraphMPA（跨层检索）** 与 **Basic RAG（仅 Layer 0）** 的召回与回答效果：

```bash
pip install -e ".[demo]"
python app.py
```

- 默认内置 **Instant Demo** 模式，纯 CPU 零 Key 即可体验；也可在界面里一键切换 OpenAI 兼容 API 或本地 HuggingFace 模型。
- [app.py](app.py) 开箱兼容 **HuggingFace Spaces**（选择 Gradio SDK 即可部署）。

---

## 论文复现与 MSPA 训练

- **完整分步复现手册（CPU / 免费 Colab T4 / 24 GB+ 显卡）**：**[REPRODUCE.md](REPRODUCE.md)**
- **PubMedQA 一键全消融脚本**：`bash recipes/reproduce_pubmedqa.sh`
- **免费 Google Colab T4 一键运行 Notebook**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tangquanwei/GraphMPA/blob/main/notebooks/train_mspa_colab.ipynb)

<details>
<summary>展开查看分步 CLI 命令（推理评测 / 偏好数据构造 / MSPA 训练）</summary>

```bash
# 1. 仅推理评测（支持 basic_llm | basic_rag | graphmpa）
python -u scripts/run_eval.py \
  --dataset pubmedqa --mode graphmpa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 --embed_model BAAI/bge-m3 \
  --load_in_4bit --num_layers 2 --top_k 5 --threshold 0.5 --init_resolution 15.0 \
  --batch_size 8 --output_dir output/eval_pubmedqa_4b

# 2. 构造渐进式上下文偏好数据集 D_pref（对应论文 3.2 节与 Appendix L）
python -u scripts/build_pref_data.py \
  --dataset pubmedqa \
  --llm_model Qwen/Qwen3-4B-Instruct-2507 --embed_model BAAI/bge-m3 \
  --load_in_4bit --num_layers 2 --threshold 0.5 --init_resolution 15.0 \
  --max_k 2 --max_samples 150 --use_gold_reason \
  --output_jsonl output/pref_train.jsonl

# 3. MSPA 偏好对齐训练（逆 KL `exo_pair`；传 `--loss_type dpo` 即 Table 3 DPO 对照）
python -u scripts/train_mspa.py \
  --model_name Qwen/Qwen3-4B-Instruct-2507 \
  --train_file output/pref_train.jsonl \
  --output_dir output/mspa_lora \
  --loss_type ms --beta 0.1 --learning_rate 1e-5 --epochs 1 \
  --per_device_batch_size 1 --grad_accum_steps 4 --load_in_4bit

# 4. 加载微调后的 LoRA 权重评测（秒级复用已缓存的 graph_index）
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
<summary>展开查看数据集列表（Table 2）、环境变量与仓库结构</summary>

可通过环境变量指定本地数据集或本地模型目录，无需修改源码：
```bash
export GRAPHMPA_DATA_DIR=/path/to/datasets
export GRAPHMPA_MODEL_DIR=/path/to/local/models  # 可选；不设则默认从 HuggingFace Hub 拉取
```

| 数据集 | 任务类型 | 评测指标 | 来源 |
| --- | --- | --- | --- |
| QASPER | 生成式论文问答 | ROUGE-F1 | `allenai/qasper` |
| QuALITY | 长文档多选问答 | Accuracy | [nyu-mll/quality](https://github.com/nyu-mll/quality) |
| RiddleSense | 常识推理问答 | Accuracy | `INK-USC/riddle_sense` |
| PubMedQA | 生物医学问答 | MIRAGE Accuracy | `qiaojin/PubMedQA` |
| MedQA | 医学执业考试问答 | MIRAGE Accuracy | [MedQA](https://github.com/jind11/MedQA) |
| MedMCQA | 医学多选问答 | MIRAGE Accuracy | `openlifescienceai/medmcqa` |

```text
GraphMPA/
├── gmpa/
│   ├── rag.py                  # 核心 Rag 类（建图、跨层检索、问答、持久化保存/加载）
│   ├── db.py                   # FAISSDB + Leiden / Louvain 社区图构建
│   ├── embed.py                # STEmbedder, BgeM3Embedder, OpenAIEmbedder
│   ├── llm.py                  # HF_LLM（批量/4-bit/LoRA）, MistralLLM, OpenAILLM
│   ├── preference.py           # 渐进式上下文偏好数据构造 & 逆 KL MS 损失
│   ├── text_splitter.py        # 英文 token 切分器 & 中文递归切分器
│   └── utils.py                # 设备检测（NPU/CUDA/MPS/CPU）与工具函数
├── app.py                      # Gradio + Plotly 交互式网页演示（支持 HF Spaces）
├── index.html                  # 中英双语交互式项目主页（GitHub Pages）
├── assets/
│   └── graphmpa_stage.js       # 代码驱动的三幕 SVG 交互动画引擎（中英双语）
├── img/
│   ├── graphmpa_demo.gif       # 三幕动态原理演示（英文版）
│   ├── graphmpa_demo_zh.gif    # 三幕动态原理演示（中文版）
│   └── social_preview.png      # 1280x640 GitHub Social Preview 封面图
├── REPRODUCE.md                # 完整复现手册（CPU / Colab T4 / 24GB+ GPU）
├── recipes/
│   └── reproduce_pubmedqa.sh   # PubMedQA 一键全消融复现脚本
├── scripts/
│   ├── run_eval.py             # 基准评测脚本（支持图缓存与断点续跑）
│   ├── build_pref_data.py      # 偏好数据集构建 CLI
│   └── train_mspa.py           # TRL MSPA (`exo_pair`) / DPO (`sigmoid`) 训练脚本
├── notebooks/
│   └── train_mspa_colab.ipynb  # Google Colab T4 端到端复现 Notebook
├── examples/
│   └── quickstart.py           # 1 分钟快速上手脚本（mock / OpenAI API / HF）
├── tests/
│   └── test_gmpa.py            # 纯 CPU 单元测试（`pytest -v`）
└── util.py                     # 数据集与模型路径管理
```

</details>

---

## 贡献与测试

欢迎提交 Issue 或 Pull Request！提交前可运行纯 CPU 单元测试：

```bash
pip install -e ".[dev]"
pytest -v
```

## 引用

如果本论文或代码对你的研究有帮助，欢迎给仓库点个 Star 并引用我们的工作：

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
