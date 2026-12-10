import gc
import json
import os
import pickle
from typing import Literal, Optional

from loguru import logger
from tqdm import tqdm

from .db import FAISSDB
from .embed import BaseEmbedder
from .llm import BaseLLM


DEFAULT_QA_PROMPT = """Given the Question, Context below, provide a logical reasoning to get the answer. Please use the format of: ###Reason: <reason>
###Answer: <answer>.

Question: {question}

Context: {context}"""


class Rag:
    def __init__(
        self,
        embedder: BaseEmbedder,
        qa_llm: BaseLLM,
        summary_llm: Optional[BaseLLM] = None,
    ):
        self.embedder = embedder
        self.qa_llm: BaseLLM = qa_llm
        self.summary_llm: BaseLLM = summary_llm if summary_llm else qa_llm
        self.layers: list[FAISSDB] = []
        self.num_layers: Optional[int] = None
        self.summary_cache: Optional[dict] = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_k: Optional[int] = None,
        strategy: str = "topk",
        sort_by_embedding: bool = True,
        from_layer: bool = False,
    ):
        """
        Retrieve relevant documents across all layers of the hierarchical graph.

        Args:
            query: Input question or search string.
            top_k: Number of candidates retrieved per layer (and default final cap).
            use_k: Final number of documents to return (defaults to `top_k`).
            strategy: Retrieval strategy name (kept for API compatibility).
            sort_by_embedding: If True, rank candidates across all layers by descending
                similarity score (Equation 6 in the GraphMPA paper).
            from_layer: If True, return a list of `((score, text), layer_idx)` tuples
                preserving layer provenance.
        """
        if not self.layers:
            return []

        limit = top_k if use_k is None else min(use_k, top_k)

        if from_layer:
            layered_results = []
            for i, layer in enumerate(self.layers):
                result = layer.retrieve(query, top_k)
                layered_results.extend([(r, i) for r in result])
            if sort_by_embedding:
                layered_results.sort(key=lambda x: x[0][0], reverse=True)
            return layered_results[:limit]

        results = []
        for layer in self.layers:
            result = layer.retrieve(query, top_k)
            results.extend(result)

        if sort_by_embedding:
            # FAISS IndexFlatIP returns inner products where higher is more similar.
            results.sort(key=lambda x: x[0], reverse=True)

        texts = [text for _, text in results]
        return texts[:limit]

    # Backward-compatible typo alias
    retrive = retrieve

    def answer(
        self,
        question: str,
        top_k: int = 5,
        max_new_tokens: int = 256,
        prompt_template: str = DEFAULT_QA_PROMPT,
        sort_by_embedding: bool = True,
        return_context: bool = False,
    ):
        """Retrieve context from the graph and generate a reasoned answer."""
        context = self.retrieve(
            question, top_k=top_k, sort_by_embedding=sort_by_embedding
        )
        prompt = prompt_template.format(question=question, context=context)
        response = self.qa_llm.answer_question(prompt, max_new_tokens=max_new_tokens)
        if return_context:
            return response, context
        return response

    def build(
        self,
        document: str | list[str],
        community_algorithm: Literal["louvain", "leiden"] = "leiden",
        top_k: int = 10,
        num_layers: int = 2,
        threshold: float = 0.5,
        summarization_length: int = 256,
        seed: int = 123,
        init_resolution: float = 1,
        normalize_embeddings: bool = True,
        chunk_size: int = 100,
        chunk_overlap: int = 0,
        chinese: bool = False,
        cache_file_name: Optional[str] = None,
        enable_large_chunk_summary: bool = False,
        large_chunk_size: int = 512,
        summary_batch_size: int = 1,
    ):
        self.clear()

        if cache_file_name:
            try:
                with open(cache_file_name, "rb") as f:
                    self.summary_cache = pickle.load(f)
                logger.info(f"Loaded summary cache from {cache_file_name}")
            except Exception as e:
                logger.warning(f"Could not load cache {cache_file_name}: {e}")
                parent_dir = os.path.dirname(cache_file_name)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                self.summary_cache = {}
                logger.info("Initialized empty summary_cache")

        current_doc = document
        for i in tqdm(range(num_layers), desc="Build layers"):
            db = FAISSDB(self.embedder, llm=self.summary_llm)

            if isinstance(current_doc, str):
                db.from_document(
                    current_doc,
                    normalize_embeddings=normalize_embeddings,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    chinese=chinese,
                    enable_large_chunk_summary=enable_large_chunk_summary,
                    large_chunk_size=large_chunk_size,
                    summary_max_new_tokens=summarization_length,
                )
            elif isinstance(current_doc, list):
                db.from_list(current_doc, normalize_embeddings=normalize_embeddings)
            else:
                raise ValueError("document must be a string or a list of strings")

            self.layers.append(db)

            if num_layers - i == 1:
                continue

            if community_algorithm == "louvain":
                community_context = db.build_graph_louvain(
                    top_k=top_k,
                    threshold=threshold,
                    seed=seed,
                    init_resolution=init_resolution,
                )
            elif community_algorithm == "leiden":
                community_context = db.build_graph_leiden(
                    top_k=top_k,
                    threshold=threshold,
                    seed=seed,
                    init_resolution=init_resolution,
                )
            else:
                raise ValueError("community_algorithm must be either leiden or louvain")

            if not community_context:
                logger.warning(
                    f"No communities found at layer {i}; stopping hierarchy early."
                )
                break

            summarization_outputs = []
            model = self.summary_llm if self.summary_llm else self.qa_llm
            if summary_batch_size > 1:
                results_map: dict[str, str] = (
                    dict(self.summary_cache) if self.summary_cache is not None else {}
                )
                uncached = [t for t in community_context if t not in results_map]
                for start in tqdm(
                    range(0, len(uncached), summary_batch_size),
                    desc="Summarizing communities (batched)",
                ):
                    batch = uncached[start : start + summary_batch_size]
                    try:
                        batch_outs = model.summarize_batch(
                            batch,
                            max_new_tokens=summarization_length,
                            batch_size=summary_batch_size,
                        )
                        for t, out in zip(batch, batch_outs):
                            if out:
                                results_map[t] = out
                                if self.summary_cache is not None:
                                    self.summary_cache[t] = out
                    except Exception as e:
                        logger.warning(f"Batched summarization failed ({e}); falling back sequentially.")
                        model.reload_model()
                        for t in batch:
                            try:
                                out = model.summarize(t, max_new_tokens=summarization_length)
                                if out:
                                    results_map[t] = out
                                    if self.summary_cache is not None:
                                        self.summary_cache[t] = out
                            except Exception as e2:
                                logger.warning(f"Summarization failed ({e2}), input len={len(t)}")
                                model.reload_model()
                for text in community_context:
                    out = results_map.get(text)
                    if out:
                        summarization_outputs.append(out)
            else:
                for text in tqdm(community_context, desc="Summarizing communities"):
                    if self.summary_cache is not None and text in self.summary_cache:
                        output = self.summary_cache[text]
                    else:
                        try:
                            output = model.summarize(
                                text,
                                max_new_tokens=summarization_length,
                            )
                            if self.summary_cache is not None:
                                self.summary_cache[text] = output
                        except Exception as e:
                            logger.warning(
                                f"Summarization failed ({e}), input len={len(text)}"
                            )
                            model.reload_model()
                            continue

                    if output:
                        summarization_outputs.append(output)

            if not summarization_outputs:
                logger.warning(
                    f"All community summarizations failed at layer {i}; stopping hierarchy early."
                )
                break

            lengths = list(map(len, summarization_outputs))
            logger.info(
                f"summarization_outputs l, m, n= {len(lengths)},{max(lengths)},{min(lengths)}"
            )
            current_doc = summarization_outputs

        self.num_layers = len(self.layers)

        if cache_file_name and self.summary_cache is not None:
            parent_dir = os.path.dirname(cache_file_name)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            with open(cache_file_name, "wb") as f:
                pickle.dump(self.summary_cache, f)
            logger.info(f"Saved summary_cache (len={len(self.summary_cache)}) to {cache_file_name}")

    def save(self, save_dir: str):
        """Persist all constructed graph layers to disk so they can be reloaded without re-summarizing."""
        os.makedirs(save_dir, exist_ok=True)
        for idx, db in enumerate(self.layers):
            db.save(os.path.join(save_dir, f"layer_{idx}"))
        metadata = {"num_layers": len(self.layers)}
        with open(os.path.join(save_dir, "rag_meta.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved GraphMPA index ({len(self.layers)} layers) to {save_dir}")

    @classmethod
    def load(
        cls,
        save_dir: str,
        embedder: BaseEmbedder,
        qa_llm: BaseLLM,
        summary_llm: Optional[BaseLLM] = None,
        use_gpu: bool = False,
    ) -> "Rag":
        with open(os.path.join(save_dir, "rag_meta.json"), "r", encoding="utf-8") as f:
            metadata = json.load(f)
        rag = cls(embedder=embedder, qa_llm=qa_llm, summary_llm=summary_llm)
        for idx in range(metadata["num_layers"]):
            layer_dir = os.path.join(save_dir, f"layer_{idx}")
            db = FAISSDB.load(
                layer_dir,
                embedder=embedder,
                llm=rag.summary_llm,
                use_gpu=use_gpu,
            )
            rag.layers.append(db)
        rag.num_layers = len(rag.layers)
        logger.info(f"Loaded GraphMPA index ({rag.num_layers} layers) from {save_dir}")
        return rag

    def clear(self):
        self.layers = []
        self.num_layers = None
        gc.collect()

    def get_stat(self):
        return [db.get_report() for db in self.layers]
