"""
Build the Mode-Seeking Preference Dataset (D_pref) for GraphMPA.

Implements Section 3.2 & Appendix L of the ACL 2025 Findings paper:
  1. Loads training QAs and builds/reloads a 2-layer hierarchical GraphMPA index.
  2. Retrieves top-K nodes per query and forms progressive context subsets C_1 ... C_K.
  3. Formats TRL-compatible preference pairs:
       chosen   = "###Reason: <reasoning>\\n###Answer: <answer>"
       rejected = "<answer>"

Example (PubMedQA train split [0:500], 4-bit Qwen3-4B + BGE-M3):
    python scripts/build_pref_data.py \
        --dataset pubmedqa \
        --llm_model Qwen/Qwen3-4B-Instruct-2507 \
        --embed_model BAAI/bge-m3 \
        --load_in_4bit \
        --max_k 5 \
        --use_gold_reason \
        --output_jsonl output/pubmedqa_pref_train.jsonl

Zero-GPU smoke test:
    python scripts/build_pref_data.py --dataset pubmedqa --backend mock --output_jsonl output/mock_pref.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from gmpa import (
    BaseEmbedder,
    BaseLLM,
    HF_LLM,
    OpenAIEmbedder,
    OpenAILLM,
    Rag,
    STEmbedder,
    build_preference_samples,
)


PUBMEDQA_RAG_PROMPT = """Given the biomedical Question and Context below, write a brief 1-2 sentence reasoning and then answer strictly with one of: yes, no, or maybe.
Use the exact format:
###Reason: <1-2 concise sentences based on the context>
###Answer: <yes or no or maybe>

Question: {question}

Context:
{context}"""


class _MockEmbedder(BaseEmbedder):
    def __init__(self, dim: int = 64):
        self.dim = dim

    def encode(
        self, text: str | Sequence[str], normalize_embeddings: bool = True, **kwargs
    ) -> np.ndarray:
        texts = [text] if isinstance(text, str) else list(text)
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, t in enumerate(texts):
            for tok in re.findall(r"[a-zA-Z0-9]+", t.lower()):
                idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
                mat[row, idx] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            mat = mat / norms
        return np.ascontiguousarray(mat, dtype=np.float32)


class _MockLLM(BaseLLM):
    def summarize(self, context: str, max_new_tokens: int = 192) -> str:
        return f"[Summary] {context.strip()[:160]}"

    def answer_question(self, question: str, max_new_tokens: int = 192) -> str:
        return "The retrieved clinical evidence supports the gold conclusion."

    def reload_model(self):
        pass


def load_pubmedqa_train(
    max_samples: int = 500,
    use_gold_reason: bool = False,
    mock_offline: bool = False,
) -> tuple[list[str], list[dict]]:
    """Load PubMedQA pqa_labeled train split [0:max_samples] (disjoint from test [500:1000])."""
    if mock_offline:
        corpus = [
            "Drug A reduced blood pressure by 15 mmHg compared to placebo in a randomized trial.",
            "No severe adverse events were observed in the Drug A treatment arm.",
            "Surgical technique B shortened recovery time compared to standard open surgery.",
            "Recurrence rates did not differ significantly between technique B and open surgery.",
        ]
        items = [
            {
                "question": "Does Drug A reduce blood pressure?",
                "answer": "yes",
                **({"reason": "The randomized trial showed a 15 mmHg reduction vs placebo."} if use_gold_reason else {}),
            },
            {
                "question": "Does technique B increase recurrence rates?",
                "answer": "no",
                **({"reason": "Recurrence rates did not differ significantly."} if use_gold_reason else {}),
            },
        ]
        return corpus, items[:max_samples]

    from datasets import load_dataset

    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    limit = min(max_samples, 500, len(ds))
    corpus: list[str] = []
    qa_items: list[dict] = []
    for idx in range(limit):
        row = ds[idx]
        corpus.extend(row["context"]["contexts"])
        item = {
            "question": row["question"],
            "answer": str(row["final_decision"]).strip().lower(),
        }
        if use_gold_reason and row.get("long_answer"):
            item["reason"] = str(row["long_answer"]).strip()
        qa_items.append(item)
    return corpus, qa_items


def build_backends(args):
    if args.backend == "mock":
        return _MockEmbedder(), _MockLLM()
    if args.backend == "openai":
        return (
            OpenAIEmbedder(model=args.embed_model, base_url=args.base_url, api_key=args.api_key),
            OpenAILLM(model=args.llm_model, base_url=args.base_url, api_key=args.api_key),
        )
    if args.backend == "hf":
        return (
            STEmbedder(args.embed_model, device_map=args.device),
            HF_LLM(
                args.llm_model,
                device_map="auto" if args.device is None else args.device,
                load_in_4bit=args.load_in_4bit,
            ),
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def parse_args():
    parser = argparse.ArgumentParser(description="Build GraphMPA MSPA preference dataset")
    parser.add_argument("--dataset", choices=["pubmedqa"], default="pubmedqa")
    parser.add_argument("--backend", choices=["hf", "openai", "mock"], default="hf")
    parser.add_argument("--llm_model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--embed_model", default="BAAI/bge-m3")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--base_url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY"))

    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--init_resolution", type=float, default=1.0)
    parser.add_argument("--graph_top_k", type=int, default=10)
    parser.add_argument("--max_k", type=int, default=5, help="Max progressive context size C_1..C_K.")
    parser.add_argument("--max_samples", type=int, default=500, help="Number of train QAs (<=500).")
    parser.add_argument(
        "--use_gold_reason",
        action="store_true",
        help="Use dataset's gold long_answer as reasoning (faster); omit to synthesize CoT via LLM.",
    )
    parser.add_argument("--index_dir", default="output/pubmedqa_train_graph_index")
    parser.add_argument("--output_jsonl", default="output/pubmedqa_pref_train.jsonl")
    return parser.parse_args()


def main():
    args = parse_args()
    corpus, qa_items = load_pubmedqa_train(
        max_samples=args.max_samples,
        use_gold_reason=args.use_gold_reason,
        mock_offline=(args.backend == "mock"),
    )
    print(f"Loaded {len(qa_items)} train QAs and {len(corpus)} corpus passages.")

    embedder, llm = build_backends(args)
    index_dir = Path(args.index_dir)

    if (index_dir / "rag_meta.json").exists():
        print(f"Reloading cached train graph index from {index_dir}")
        rag = Rag.load(str(index_dir), embedder=embedder, qa_llm=llm)
    else:
        rag = Rag(embedder=embedder, qa_llm=llm)
        rag.build(
            document=corpus,
            community_algorithm="leiden",
            top_k=args.graph_top_k,
            num_layers=args.num_layers,
            threshold=args.threshold,
            init_resolution=args.init_resolution,
            summarization_length=192,
            normalize_embeddings=True,
            cache_file_name=str(index_dir.parent / "train_summary_cache.pkl"),
            summary_batch_size=8 if args.backend == "hf" else 1,
        )
        rag.save(str(index_dir))

    samples = build_preference_samples(
        qa_items=qa_items,
        rag=rag,
        llm=llm,
        max_k=args.max_k,
        prompt_template=PUBMEDQA_RAG_PROMPT,
        numbered_context=True,
        output_jsonl=args.output_jsonl,
    )
    print(f"Built {len(samples)} preference pairs -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
