import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from gmpa import (
    BaseEmbedder,
    BaseLLM,
    Rag,
    build_preference_samples,
    format_chosen_response,
    format_rejected_response,
)
from gmpa.text_splitter import ChineseRecursiveTextSplitter, split_text


class DeterministicEmbedder(BaseEmbedder):
    def __init__(self, dim: int = 64):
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
            for tok in re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", t.lower()):
                idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
                mat[row, idx] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            mat = mat / norms
        return np.ascontiguousarray(mat, dtype=np.float32)


class DeterministicLLM(BaseLLM):
    def __init__(self):
        self.summarize_calls = 0

    def summarize(self, context: str, max_new_tokens: int = 256) -> str:
        self.summarize_calls += 1
        first = context.strip().splitlines()[0]
        return f"Summary({self.summarize_calls}): {first[:120]}"

    def answer_question(self, question: str, max_new_tokens: int = 256) -> str:
        return "###Reason: Based on retrieved evidence.\n###Answer: Shanghai"

    def reload_model(self):
        pass


SAMPLE_TEXT = Path("data/sample_cities.txt").read_text(encoding="utf-8")


def test_splitters():
    zh_text = "上海是中国最大的城市之一。它位于长江入海口！北京是中国的首都，位于华北地区。"
    zh_splitter = ChineseRecursiveTextSplitter(chunk_size=15, chunk_overlap=0)
    zh_chunks = zh_splitter.split_text(zh_text)
    assert len(zh_chunks) >= 2

    class _Tok:
        def encode(self, s):
            return s.split()

    en_chunks = split_text(SAMPLE_TEXT, tokenizer=_Tok(), max_tokens=30, overlap=0)
    assert len(en_chunks) >= 3


def test_rag_build_retrieve_leiden_and_louvain(tmp_path):
    embedder = DeterministicEmbedder()
    llm = DeterministicLLM()
    rag = Rag(embedder, llm)

    cache_file = str(tmp_path / "cache" / "summaries.pkl")
    rag.build(
        document=SAMPLE_TEXT,
        community_algorithm="leiden",
        num_layers=2,
        threshold=0.1,
        chunk_size=40,
        enable_large_chunk_summary=True,
        large_chunk_size=120,
        normalize_embeddings=True,
        cache_file_name=cache_file,
    )
    assert len(rag.layers) >= 1
    assert Path(cache_file).exists()

    # Check retrieve & backward-compatible retrive alias
    docs = rag.retrieve("Shanghai Yangtze River port", top_k=3, sort_by_embedding=True)
    docs_alias = rag.retrive("Shanghai Yangtze River port", top_k=3, sort_by_embedding=True)
    assert docs == docs_alias
    assert len(docs) == 3
    assert any("Shanghai" in d for d in docs)

    # Check from_layer returns ((score, text), layer_idx) sorted descending
    layered = rag.retrieve("Shanghai", top_k=3, sort_by_embedding=True, from_layer=True)
    assert layered is not None
    assert len(layered) > 0
    scores = [item[0][0] for item in layered]
    assert scores == sorted(scores, reverse=True)

    # Check top_k larger than total chunks does not crash
    many = rag.retrieve("Beijing", top_k=999)
    assert len(many) > 0

    # Check Louvain path as well
    rag_louvain = Rag(embedder, llm)
    rag_louvain.build(
        document=SAMPLE_TEXT,
        community_algorithm="louvain",
        num_layers=2,
        threshold=0.1,
        chunk_size=40,
        normalize_embeddings=True,
    )
    assert len(rag_louvain.layers) >= 1


def test_rag_save_load_roundtrip(tmp_path):
    embedder = DeterministicEmbedder()
    llm = DeterministicLLM()
    rag = Rag(embedder, llm)
    rag.build(
        document=SAMPLE_TEXT,
        num_layers=2,
        threshold=0.1,
        chunk_size=40,
        normalize_embeddings=True,
    )

    save_dir = str(tmp_path / "saved_graph")
    rag.save(save_dir)

    reloaded = Rag.load(save_dir, embedder=embedder, qa_llm=llm)
    assert reloaded.num_layers == rag.num_layers
    q = "Where is Beijing located?"
    assert reloaded.retrieve(q, top_k=3) == rag.retrieve(q, top_k=3)


def test_preference_dataset_builder(tmp_path):
    embedder = DeterministicEmbedder()
    llm = DeterministicLLM()
    rag = Rag(embedder, llm)
    rag.build(
        document=SAMPLE_TEXT,
        num_layers=2,
        threshold=0.1,
        chunk_size=40,
        normalize_embeddings=True,
    )

    out_jsonl = str(tmp_path / "pref.jsonl")
    qa_items = [
        {"question": "What is the capital of China?", "answer": "Beijing"},
        {
            "question": "Which river flows through Shanghai?",
            "answer": "Huangpu River",
            "reason": "The context explicitly states the Huangpu River flows through Shanghai.",
        },
    ]
    samples = build_preference_samples(
        qa_items=qa_items,
        rag=rag,
        llm=llm,
        max_k=3,
        output_jsonl=out_jsonl,
    )
    assert len(samples) == 6  # 2 questions * k in {1, 2, 3}
    assert samples[0]["chosen"].startswith("###Reason:")
    assert "###Answer: Beijing" in samples[0]["chosen"]
    assert samples[0]["rejected"] == "Beijing"
    assert format_chosen_response("r", "a") == "###Reason: r\n###Answer: a"
    assert format_rejected_response(" yes ") == "yes"

    lines = Path(out_jsonl).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6
    parsed = json.loads(lines[0])
    assert {"prompt", "chosen", "rejected"} <= set(parsed.keys())


def test_util_imports_cleanly():
    import util

    assert "qwen_7b" in util.MODEL_PATH
    assert util.MODEL_PATH["llama_3b"].endswith("Llama-3.2-3B-Instruct")
    assert util.locate_answer("Option B") == "B"


def test_quickstart_mock_cli():
    proc = subprocess.run(
        [sys.executable, "examples/quickstart.py", "--backend", "mock"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "=== Answer ===" in proc.stdout


def test_run_eval_mock_cli(tmp_path):
    out_dir = tmp_path / "eval_mock"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_eval.py",
            "--dataset",
            "pubmedqa",
            "--mode",
            "graphmpa",
            "--backend",
            "mock",
            "--threshold",
            "0.1",
            "--output_dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "=== Evaluation Summary ===" in proc.stdout
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["num_samples"] == 3
    assert (out_dir / "predictions.jsonl").exists()


def test_build_pref_data_mock_cli(tmp_path):
    out_jsonl = tmp_path / "pref.jsonl"
    index_dir = tmp_path / "train_idx"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/build_pref_data.py",
            "--dataset",
            "pubmedqa",
            "--backend",
            "mock",
            "--threshold",
            "0.1",
            "--max_k",
            "2",
            "--use_gold_reason",
            "--index_dir",
            str(index_dir),
            "--output_jsonl",
            str(out_jsonl),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Built 4 preference pairs" in proc.stdout
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    first = json.loads(lines[0])
    assert first["chosen"].startswith("###Reason:")
    assert "###Answer:" in first["chosen"]
