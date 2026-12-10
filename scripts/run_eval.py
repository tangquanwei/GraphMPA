"""
End-to-end Benchmark Inference & Evaluation Script for GraphMPA.

Supports evaluating:
  - basic_llm : Direct LLM answering without retrieval (Table 1 / Table 3 w/o Retrieval)
  - basic_rag : 1-layer dense retrieval without community summarization (Table 1 / Table 3 w/o Summarization)
  - graphmpa  : Multi-layer hierarchical graph + Leiden community summarization (Table 1 / Table 3)

Currently supports `pubmedqa` (auto-downloaded from HuggingFace Hub `qiaojin/PubMedQA`
`pqa_labeled`, or from local `pqal_test_set.json`).

Example (Colab T4 15GB with 4-bit Qwen2.5-7B-Instruct + BGE-M3):
    python scripts/run_eval.py \
        --dataset pubmedqa \
        --mode graphmpa \
        --llm_model Qwen/Qwen2.5-7B-Instruct \
        --embed_model BAAI/bge-m3 \
        --load_in_4bit \
        --top_k 5 \
        --batch_size 4 \
        --output_dir output/eval_pubmedqa_qwen7b

Zero-GPU smoke test:
    python scripts/run_eval.py --dataset pubmedqa --backend mock --max_samples 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from tqdm.auto import tqdm

from gmpa import BaseEmbedder, BaseLLM, HF_LLM, OpenAIEmbedder, OpenAILLM, Rag, STEmbedder


PUBMEDQA_RAG_PROMPT = """Given the biomedical Question and Context below, write a brief 1-2 sentence reasoning and then answer strictly with one of: yes, no, or maybe.
Use the exact format:
###Reason: <1-2 concise sentences based on the context>
###Answer: <yes or no or maybe>

Question: {question}

Context:
{context}"""

PUBMEDQA_NO_RAG_PROMPT = """Given the biomedical Question below, write a brief 1-2 sentence reasoning and then answer strictly with one of: yes, no, or maybe.
Use the exact format:
###Reason: <1-2 concise sentences>
###Answer: <yes or no or maybe>

Question: {question}"""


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

    def answer_question(self, question: str, max_new_tokens: int = 128) -> str:
        return "###Reason: Based on the biomedical evidence.\n###Answer: yes"

    def reload_model(self):
        pass


def extract_pubmedqa_answer(response: str) -> str:
    """Extract normalized 'yes' | 'no' | 'maybe' | 'unknown' from model output."""
    text = response.strip()
    # Prefer the segment after the last Answer marker
    for marker in ("###Answer:", "##Answer:", "Answer:"):
        if marker.lower() in text.lower():
            idx = text.lower().rfind(marker.lower())
            tail = text[idx + len(marker) :].strip()
            match = re.search(r"\b(yes|no|maybe)\b", tail, flags=re.IGNORECASE)
            if match:
                return match.group(1).lower()

    # Fallback: search anywhere in the response (prefer last occurrence)
    matches = re.findall(r"\b(yes|no|maybe)\b", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].lower()
    return "unknown"


def load_pubmedqa(
    max_samples: int | None = None,
    test_start: int = 500,
    local_test_json: str | None = None,
    mock_offline: bool = False,
) -> tuple[list[str], list[dict]]:
    """
    Load PubMedQA (pqa_labeled) corpus passages and test QA pairs.

    Standard split uses 500 test questions (indices [500:1000] of `pqa_labeled`
    when loading from HuggingFace Hub, matching the 500 TestQAs in Table 2).
    """
    if mock_offline:
        corpus = [
            "A randomized trial showed that drug A significantly reduces blood pressure compared to placebo.",
            "Patients treated with drug A had a 20% lower incidence of hypertension events.",
            "In surgical cohort B, laparoscopic repair yielded shorter hospital stays than open repair.",
            "Long-term follow-up showed no significant difference in recurrence rates between the two procedures.",
            "Biomarker X strongly correlated with early-stage disease progression in 200 patients.",
            "Additional multicenter trials are needed before biomarker X is used for routine screening.",
        ]
        qas = [
            {"id": "mock_0", "question": "Does drug A reduce blood pressure?", "answer": "yes"},
            {"id": "mock_1", "question": "Does laparoscopic repair have higher recurrence?", "answer": "no"},
            {"id": "mock_2", "question": "Is biomarker X ready for routine clinical screening?", "answer": "maybe"},
        ]
        return corpus, qas[: max_samples or len(qas)]

    if local_test_json:
        with open(local_test_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        corpus: list[str] = []
        qas: list[dict] = []
        for item_id, item in raw.items():
            corpus.extend(item["CONTEXTS"])
            qas.append(
                {
                    "id": str(item_id),
                    "question": item["QUESTION"],
                    "answer": str(item["final_decision"]).strip().lower(),
                }
            )
        if max_samples is not None:
            qas = qas[:max_samples]
        return corpus, qas

    from datasets import load_dataset

    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    total = len(ds)
    test_indices = list(range(test_start, total))
    if max_samples is not None:
        test_indices = test_indices[:max_samples]

    # Collect passages from the evaluated test documents (matches Table 2's ~1,500 docs for 500 test QAs)
    corpus = []
    qas = []
    for idx in test_indices:
        row = ds[idx]
        corpus.extend(row["context"]["contexts"])
        qas.append(
            {
                "id": str(row.get("pubid", idx)),
                "question": row["question"],
                "answer": str(row["final_decision"]).strip().lower(),
            }
        )
    return corpus, qas


def build_backends(args):
    if args.backend == "mock":
        return _MockEmbedder(), _MockLLM()
    if args.backend == "openai":
        embedder = OpenAIEmbedder(
            model=args.embed_model,
            base_url=args.base_url,
            api_key=args.api_key,
        )
        llm = OpenAILLM(
            model=args.llm_model,
            base_url=args.base_url,
            api_key=args.api_key,
        )
        return embedder, llm
    if args.backend == "hf":
        embedder = STEmbedder(args.embed_model, device_map=args.device)
        llm = HF_LLM(
            args.llm_model,
            device_map="auto" if args.device is None else args.device,
            adapter_path=args.adapter_path,
            load_in_4bit=args.load_in_4bit,
        )
        return embedder, llm
    raise ValueError(f"Unsupported backend: {args.backend}")


def parse_args():
    parser = argparse.ArgumentParser(description="GraphMPA Benchmark Evaluation")
    parser.add_argument("--dataset", choices=["pubmedqa"], default="pubmedqa")
    parser.add_argument(
        "--mode",
        choices=["basic_llm", "basic_rag", "graphmpa"],
        default="graphmpa",
    )
    parser.add_argument("--backend", choices=["hf", "openai", "mock"], default="hf")
    parser.add_argument("--llm_model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--embed_model", default="BAAI/bge-m3")
    parser.add_argument("--adapter_path", default=None, help="Optional MSPA LoRA adapter.")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--base_url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY"))

    # GraphMPA hyperparameters (paper defaults)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--top_k", type=int, default=5, help="Retrieval top-k passages.")
    parser.add_argument("--graph_top_k", type=int, default=10, help="Top-k edges per node.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Edge similarity threshold tau.")
    parser.add_argument("--init_resolution", type=float, default=1.0, help="Community resolution gamma (>1 yields smaller, tighter communities).")
    parser.add_argument("--community_algorithm", choices=["leiden", "louvain"], default="leiden")
    parser.add_argument("--summarization_length", type=int, default=192)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)

    # Dataset & I/O
    parser.add_argument("--max_samples", type=int, default=None, help="Cap test QAs for quick runs.")
    parser.add_argument("--local_test_json", default=None, help="Optional local pqal_test_set.json.")
    parser.add_argument("--index_dir", default=None, help="Directory to save/reload built graph index.")
    parser.add_argument("--output_dir", default="output/eval_pubmedqa")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing predictions.jsonl and recompute.")
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_dir = Path(args.index_dir) if args.index_dir else out_dir / "graph_index"

    corpus_docs, test_qas = load_pubmedqa(
        max_samples=args.max_samples,
        local_test_json=args.local_test_json,
        mock_offline=(args.backend == "mock"),
    )
    print(f"Dataset: {args.dataset} | Mode: {args.mode} | Docs: {len(corpus_docs)} | Test QAs: {len(test_qas)}")

    embedder, llm = build_backends(args)

    rag = None
    graph_build_sec = 0.0
    if args.mode in ("basic_rag", "graphmpa"):
        effective_layers = 1 if args.mode == "basic_rag" else args.num_layers
        t_build = time.time()
        if (index_dir / "rag_meta.json").exists():
            print(f"Reloading cached graph index from {index_dir}")
            rag = Rag.load(str(index_dir), embedder=embedder, qa_llm=llm)
        else:
            rag = Rag(embedder=embedder, qa_llm=llm)
            rag.build(
                document=corpus_docs,
                community_algorithm=args.community_algorithm,
                top_k=args.graph_top_k,
                num_layers=effective_layers,
                threshold=args.threshold,
                init_resolution=args.init_resolution,
                summarization_length=args.summarization_length,
                normalize_embeddings=True,
                cache_file_name=str(out_dir / "summary_cache.pkl"),
                summary_batch_size=args.batch_size if args.backend == "hf" else 1,
            )
            rag.save(str(index_dir))
        graph_build_sec = round(time.time() - t_build, 2)
        print(f"Graph ready ({len(rag.layers)} layers) in {graph_build_sec}s | stats: {rag.get_stat()}")

    # Prepare prompts (with multi-layer retrieval & per-layer contribution tracking)
    prompts: list[str] = []
    contexts_list: list[list[str]] = []
    layer_counts: Counter = Counter()
    for item in test_qas:
        if rag is not None:
            layered = rag.retrieve(
                item["question"],
                top_k=args.top_k,
                sort_by_embedding=True,
                from_layer=True,
            )
            ctx = [text for (_, text), _ in layered]
            for _, layer_idx in layered:
                layer_counts[f"layer_{layer_idx}"] += 1
            ctx_formatted = "\n".join(f"[{i}] {c}" for i, c in enumerate(ctx, 1))
            prompt = PUBMEDQA_RAG_PROMPT.format(
                question=item["question"], context=ctx_formatted
            )
        else:
            ctx = []
            prompt = PUBMEDQA_NO_RAG_PROMPT.format(question=item["question"])
        prompts.append(prompt)
        contexts_list.append(ctx)

    # Resume from existing predictions.jsonl if present (unless --overwrite)
    pred_path = out_dir / "predictions.jsonl"
    completed_by_id: dict[str, dict] = {}
    if pred_path.exists() and not args.overwrite:
        with open(pred_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    completed_by_id[str(rec["id"])] = rec
        if completed_by_id:
            print(f"Resuming from {len(completed_by_id)} completed predictions in {pred_path}")

    pending_indices = [
        i for i, item in enumerate(test_qas) if str(item["id"]) not in completed_by_id
    ]

    # Batched inference with incremental flush per batch
    t_inf = time.time()
    if pending_indices:
        file_mode = "w" if (args.overwrite or not completed_by_id) else "a"
        with open(pred_path, file_mode, encoding="utf-8") as f_out:
            for start in tqdm(
                range(0, len(pending_indices), args.batch_size),
                desc=f"Evaluating ({args.mode})",
            ):
                batch_ids = pending_indices[start : start + args.batch_size]
                batch_prompts = [prompts[i] for i in batch_ids]
                batch_out = llm.answer_questions_batch(
                    batch_prompts,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                )
                for i, resp in zip(batch_ids, batch_out):
                    item = test_qas[i]
                    pred = extract_pubmedqa_answer(resp)
                    gold = item["answer"]
                    rec = {
                        "id": item["id"],
                        "question": item["question"],
                        "gold": gold,
                        "pred": pred,
                        "correct": pred == gold,
                        "response": resp,
                        "retrieved_context": contexts_list[i],
                    }
                    completed_by_id[str(item["id"])] = rec
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f_out.flush()
    inference_sec = round(time.time() - t_inf, 2)

    # Aggregate metrics in canonical test_qas order
    correct = 0
    pred_counts: Counter = Counter()
    gold_counts: Counter = Counter()
    records = []
    for item in test_qas:
        rec = completed_by_id[str(item["id"])]
        correct += int(rec["correct"])
        pred_counts[rec["pred"]] += 1
        gold_counts[rec["gold"]] += 1
        records.append(rec)

    accuracy = correct / len(test_qas) if test_qas else 0.0
    metrics = {
        "dataset": args.dataset,
        "mode": args.mode,
        "backend": args.backend,
        "llm_model": args.llm_model,
        "embed_model": args.embed_model,
        "adapter_path": args.adapter_path,
        "num_layers": 0 if rag is None else len(rag.layers),
        "top_k": args.top_k,
        "threshold": args.threshold,
        "num_docs": len(corpus_docs),
        "num_samples": len(test_qas),
        "correct": correct,
        "accuracy": round(accuracy * 100.0, 2),
        "pred_distribution": dict(pred_counts),
        "gold_distribution": dict(gold_counts),
        "layer_retrieval_counts": dict(layer_counts),
        "graph_build_sec": graph_build_sec,
        "inference_sec": inference_sec,
        "total_sec": round(time.time() - t0, 2),
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n=== Evaluation Summary ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved predictions -> {pred_path}")
    print(f"Saved metrics     -> {metrics_path}")


if __name__ == "__main__":
    main()
