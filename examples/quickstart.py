"""
GraphMPA Quickstart Script.

Run a fast smoke test without GPU or API keys:
    python examples/quickstart.py --backend mock

Run with an OpenAI-compatible API (OpenAI / vLLM / Ollama / DeepSeek):
    OPENAI_API_KEY=... python examples/quickstart.py \
        --backend openai --llm-model gpt-4o-mini --embed-model text-embedding-3-small

Run with local HuggingFace models (GPU or CPU):
    python examples/quickstart.py \
        --backend hf --llm-model Qwen/Qwen2.5-7B-Instruct --embed-model BAAI/bge-m3
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from typing import Sequence

import numpy as np

from gmpa import BaseEmbedder, BaseLLM, HF_LLM, OpenAIEmbedder, OpenAILLM, Rag, STEmbedder


class MockEmbedder(BaseEmbedder):
    """Deterministic bag-of-words hashed embedder for zero-GPU smoke testing."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    def encode(
        self,
        text: str | Sequence[str],
        normalize_embeddings: bool = True,
        **kwargs,
    ) -> np.ndarray:
        texts = [text] if isinstance(text, str) else list(text)
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, t in enumerate(texts):
            tokens = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", t.lower())
            for tok in tokens:
                idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
                mat[row, idx] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            mat = mat / norms
        return np.ascontiguousarray(mat, dtype=np.float32)


class MockLLM(BaseLLM):
    """Deterministic mock LLM for verifying GraphMPA end-to-end without GPU."""

    def summarize(self, context: str, max_new_tokens: int = 256) -> str:
        first_line = context.strip().splitlines()[0]
        return f"[Summary] {first_line[:200]}"

    def answer_question(self, question: str, max_new_tokens: int = 256) -> str:
        return (
            "###Reason: Derived from the retrieved multi-layer graph nodes.\n"
            "###Answer: Mock response (pass --backend openai or --backend hf for real LLM generation)."
        )

    def reload_model(self):
        pass


def build_backends(args):
    if args.backend == "mock":
        return MockEmbedder(), MockLLM()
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


def main():
    parser = argparse.ArgumentParser(description="GraphMPA Quickstart")
    parser.add_argument(
        "--backend",
        choices=["mock", "openai", "hf"],
        default="mock",
        help="Model backend to use.",
    )
    parser.add_argument(
        "--doc",
        default="data/sample_cities.txt",
        help="Path to input text document.",
    )
    parser.add_argument(
        "--question",
        default="What is Shanghai known for and where is it located?",
        help="Question to ask over the document.",
    )
    parser.add_argument("--llm-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--embed-model", default="BAAI/bge-m3")
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter path.")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--device", default=None, help="Device for local models (cuda/mps/cpu).")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=60)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--chinese", action="store_true")
    parser.add_argument("--enable-large-chunk-summary", action="store_true")
    parser.add_argument("--save-dir", default=None, help="Optional directory to save/reload index.")
    args = parser.parse_args()

    with open(args.doc, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    embedder, llm = build_backends(args)
    rag = Rag(embedder, llm)

    rag.build(
        document=text,
        num_layers=args.num_layers,
        chunk_size=args.chunk_size,
        threshold=args.threshold,
        chinese=args.chinese,
        enable_large_chunk_summary=args.enable_large_chunk_summary,
        normalize_embeddings=True,
    )

    if args.save_dir:
        rag.save(args.save_dir)
        rag = Rag.load(args.save_dir, embedder=embedder, qa_llm=llm)

    answer, context = rag.answer(args.question, top_k=args.top_k, return_context=True)

    print("\n=== Graph Stats ===")
    for i, stat in enumerate(rag.get_stat()):
        print(f"Layer {i}: {stat}")

    print("\n=== Retrieved Context ===")
    for idx, chunk in enumerate(context, 1):
        print(f"[{idx}] {chunk}")

    print("\n=== Answer ===")
    print(answer)


if __name__ == "__main__":
    main()
