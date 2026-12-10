import os
import pickle
import re
import time
from typing import Optional

import faiss
import igraph as ig
import leidenalg as la
import networkx as nx
import numpy as np
from loguru import logger
from tqdm.auto import tqdm

from .embed import BaseEmbedder
from .llm import BaseLLM
from .text_splitter import ChineseRecursiveTextSplitter, split_text


class _FallbackTokenizer:
    """Offline fallback tokenizer if tiktoken encoding cannot be loaded."""

    def encode(self, text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


def _get_default_tokenizer():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as e:
        logger.warning(
            f"Falling back to simple regex tokenizer (tiktoken unavailable: {e})"
        )
        return _FallbackTokenizer()


class CyberDB:
    """Optional CyberDB server/client wrapper (requires `pip install CyberDB`)."""

    def __init__(
        self,
        file_name,
        start_server=True,
    ):
        try:
            import cyberdb
        except ImportError as e:
            raise ImportError(
                "CyberDB requires the optional `CyberDB` package. "
                "Install it with: pip install CyberDB"
            ) from e
        self._cyberdb = cyberdb
        self.db = None
        self.client = None
        self.proxy = None
        if start_server:
            self._start_server(file_name=file_name)

    def _start_server(
        self,
        file_name,
        host="127.0.0.1",
        port=9980,
        password="123456",
    ):
        self.db = self._cyberdb.Server()
        self.db.set_backup(file_name, cycle=60)
        self.db.start(host=host, port=port, password=password)
        return self.db

    def _get_client(
        self,
        host="127.0.0.1",
        port=9980,
        password="123456",
        times=10,
    ):
        while not self.client and times > 0:
            try:
                self.client = self._cyberdb.connect(
                    host=host, port=port, password=password
                )
            except Exception:
                time.sleep(2)
            times -= 1
        return self.client

    def get_proxy(self, times=10):
        if self.client is None:
            self._get_client()

        while not self.proxy and times > 0:
            try:
                self.proxy = self.client.get_proxy()
                self.proxy.connect()
            except Exception:
                time.sleep(2)
            times -= 1

        return self.proxy


class FAISSDB:
    def __init__(
        self,
        embedder: BaseEmbedder,
        tokenizer=None,
        llm: Optional[BaseLLM] = None,
        use_gpu: bool = False,  # requires faiss-gpu
    ) -> None:
        self.embedder = embedder
        self.tokenizer = tokenizer if tokenizer is not None else _get_default_tokenizer()
        self.use_gpu = use_gpu

        self.llm = llm
        self.embeddings: Optional[np.ndarray] = None
        self.index = None
        self.context: Optional[np.ndarray] = None  # keys
        self.values: Optional[list[str]] = None  # optional paired values
        self.normalize_embeddings: bool = False
        self.graph = None
        self.communities = None
        self.stat: dict = {}

    def len_token(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _split(
        self,
        context: str,
        chinese: bool = False,
        chunk_size: int = 100,
        chunk_overlap: int = 0,
    ) -> list[str]:
        if chinese:
            text_splitter = ChineseRecursiveTextSplitter(
                keep_separator="start",
                is_separator_regex=True,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            return text_splitter.split_text(context)

        assert self.tokenizer is not None, "No tokenizer found :("
        return split_text(
            text=context,
            tokenizer=self.tokenizer,
            max_tokens=chunk_size,
            overlap=chunk_overlap,
        )

    # Backward-compatible typo alias
    _slipt = _split

    def from_document(
        self,
        context: str,
        chinese: bool = False,
        chunk_size: int = 100,
        chunk_overlap: int = 0,
        normalize_embeddings: bool = False,
        enable_large_chunk_summary: bool = False,
        large_chunk_size: int = 512,
        summary_max_new_tokens: int = 100,
    ):
        assert context != "", "context is empty :("
        chunks: list[str] = []
        if enable_large_chunk_summary:
            if self.llm is None:
                raise ValueError(
                    "enable_large_chunk_summary=True requires an LLM instance."
                )
            large_chunks = self._split(
                context,
                chinese=chinese,
                chunk_size=large_chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for large_chunk in tqdm(large_chunks, desc="Large chunks summary"):
                summary = self.llm.summarize(
                    context=large_chunk,
                    max_new_tokens=summary_max_new_tokens,
                )
                if summary:
                    chunks.append(summary)
            if chunks:
                lengths = list(map(len, chunks))
                token_lengths = list(map(self.len_token, chunks))
                chunks_info = {
                    "len": len(chunks),
                    "max": max(lengths),
                    "avg": round(sum(lengths) / len(lengths), 2),
                    "min": min(lengths),
                    "token_max": max(token_lengths),
                    "token_avg": round(sum(token_lengths) / len(token_lengths), 2),
                    "token_min": min(token_lengths),
                }
                logger.info(f"large chunks info: {chunks_info}")

        small_chunks = self._split(
            context,
            chinese=chinese,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks.extend(small_chunks)

        self.from_list(chunks, normalize_embeddings=normalize_embeddings)

    def from_list(
        self,
        keys: list[str],
        values: Optional[list[str]] = None,
        normalize_embeddings: bool = False,
    ):
        assert isinstance(keys, list) and len(keys) > 0, "bad keys :("

        lengths = list(map(len, keys))
        token_lengths = list(map(self.len_token, keys))
        chunks_info = {
            "len": len(keys),
            "max": max(lengths),
            "avg": round(sum(lengths) / len(lengths), 2),
            "min": min(lengths),
            "token_max": max(token_lengths),
            "token_avg": round(sum(token_lengths) / len(token_lengths), 2),
            "token_min": min(token_lengths),
        }
        self.stat["chunk"] = chunks_info
        logger.info(f"chunks info: {chunks_info}")

        self.context = np.array(keys, dtype=object)
        self.values = values
        self.normalize_embeddings = normalize_embeddings

        logger.info("encoding")
        embeddings = self.embedder.encode(
            keys,
            normalize_embeddings=normalize_embeddings,
        )
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        logger.info("indexing")
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        if self.use_gpu:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
        self.index.add(self.embeddings)
        data_info = {
            "C": len(self.context),
            "E": len(self.embeddings),
            "I": self.index.ntotal,
        }
        logger.info(str(data_info))

    def retrieve(self, query: str, top_k: int) -> list[tuple[float, str]]:
        assert self.index is not None, "self.index is None"
        assert self.embeddings is not None, "self.embeddings is None"
        assert self.context is not None, "self.context is None"
        if self.index.ntotal == 0 or top_k <= 0:
            return []

        k = min(top_k, self.index.ntotal)
        embedding = self.embedder.encode(
            [query], normalize_embeddings=self.normalize_embeddings
        )
        embedding = np.ascontiguousarray(embedding, dtype=np.float32)
        D, I = self.index.search(embedding, k)

        result: list[tuple[float, str]] = []
        for d, i in zip(D.flatten(), I.flatten()):
            if i < 0:
                continue
            if self.values is not None:
                result.append((float(d), f"{self.context[i]}:{self.values[i]}"))
            else:
                result.append((float(d), str(self.context[i])))
        return result

    # Backward-compatible alias
    retrive = retrieve

    def build_graph_louvain(
        self,
        top_k: int = 10,
        threshold: float = 0.5,
        seed: int = 123,
        init_resolution: float = 1,
    ) -> list[str]:
        """
        Louvain community detection.

        init_resolution: float
            Initial resolution gamma; gamma < 1 favors larger communities,
            gamma > 1 favors smaller communities.
        """
        assert top_k > 0, "top_k should > 0"
        assert 0 < threshold < 1, "threshold should be in (0, 1)"
        assert init_resolution > 0, "init_resolution should > 0"

        k = min(top_k, self.index.ntotal)
        edges = []
        D, I = self.index.search(self.embeddings, k)
        for u, (d, i) in enumerate(zip(D, I)):
            for v, w in zip(i.tolist(), d.tolist()):
                if v < 0 or v == u:
                    continue
                if w < threshold:
                    break
                edges.append((u, v, float(w)))

        self.graph = nx.Graph()
        self.graph.add_weighted_edges_from(edges)
        V = self.graph.number_of_nodes()
        E = self.graph.number_of_edges()
        graph_info = {"V": V, "E": E}
        self.stat["graph"] = graph_info
        logger.info(f"Louvain graph: {graph_info}")

        if V == 0 or E == 0:
            logger.warning("Graph has no edges; skipping Louvain community detection.")
            return []

        resolution = init_resolution
        communities = []
        while resolution > 0:
            communities = nx.community.louvain_communities(
                self.graph,
                seed=seed,
                resolution=resolution,
            )
            if len(communities) == 0:
                resolution -= 0.95
                logger.info(f"resolution={resolution} failed")
            else:
                break

        if not communities:
            logger.warning("len(communities) == 0")
            return []

        self.communities = communities
        comm_lens = [len(c) for c in communities]
        community_info = {
            "len": len(communities),
            "max": max(comm_lens),
            "avg": round(sum(comm_lens) / len(comm_lens), 2),
            "min": min(comm_lens),
        }
        self.stat["community"] = community_info
        logger.info(f"community: {community_info}")

        community_context = [
            "\n".join(str(self.context[idx]) for idx in sorted(c))
            for c in communities
            if len(c) > 1
        ]
        if not community_context:
            logger.warning("No multi-node communities found in Louvain graph.")
            return []

        token_lens = list(map(self.len_token, community_context))
        community_context_info = {
            "token_max": max(token_lens),
            "token_avg": round(sum(token_lens) / len(token_lens), 2),
            "token_min": min(token_lens),
        }
        self.stat["community_context"] = community_context_info
        logger.info(f"community_context: {community_context_info}")

        return community_context

    def build_graph_leiden(
        self,
        top_k: int = 10,
        threshold: float = 0.5,
        seed: int = 123,
        init_resolution: Optional[float] = None,
        with_wights: bool = False,
        with_weights: Optional[bool] = None,
    ) -> list[str]:
        use_weights = with_weights if with_weights is not None else with_wights
        if init_resolution is not None:
            logger.debug(f"init_resolution={init_resolution} (ModularityVertexPartition ignores resolution)")

        self.graph = ig.Graph()
        edges = []
        weights = []
        k = min(top_k, self.index.ntotal)
        D, I = self.index.search(self.embeddings, k)
        for u, (d, i) in enumerate(zip(D, I)):
            for v, w in zip(i.tolist(), d.tolist()):
                if v < 0 or v == u:
                    continue
                if w < threshold:
                    break
                edges.append((u, v))
                weights.append(float(w))

        V = len(self.embeddings)
        self.graph.add_vertices(V)
        if edges:
            self.graph.add_edges(
                edges, attributes={"weight": weights} if use_weights else None
            )

        self.stat["graph"] = {"V": V, "E": len(edges)}
        logger.info(f"G(V, E) = ({V}, {len(edges)})")

        if not edges:
            logger.warning("Graph has no edges; skipping Leiden community detection.")
            return []

        if init_resolution is not None and init_resolution != 1.0:
            communities = la.find_partition(
                graph=self.graph,
                partition_type=la.RBConfigurationVertexPartition,
                resolution_parameter=init_resolution,
                seed=seed,
                weights=weights if use_weights else None,
            )
        else:
            communities = la.find_partition(
                graph=self.graph,
                partition_type=la.ModularityVertexPartition,
                seed=seed,
                weights=weights if use_weights else None,
            )
        self.communities = list(communities)
        comm_lens = [len(c) for c in communities]
        if comm_lens:
            logger.info(
                f"communities l, m, n= {len(comm_lens)},{max(comm_lens)},{min(comm_lens)}"
            )

        community_context = [
            "\n".join(str(self.context[idx]) for idx in c)
            for c in communities
            if len(c) > 1
        ]
        if not community_context:
            logger.warning("No multi-node communities found in Leiden graph.")
            return []

        ctx_lens = list(map(len, community_context))
        logger.info(
            f"community_context l, m, n= {len(ctx_lens)},{max(ctx_lens)},{min(ctx_lens)}"
        )
        return community_context

    def get_report(self):
        """Return statistics collected for this graph layer."""
        return self.stat

    def save(self, directory: str):
        """Persist this layer's FAISS index, contexts, embeddings, and stats."""
        os.makedirs(directory, exist_ok=True)
        index_to_write = (
            faiss.index_gpu_to_cpu(self.index) if self.use_gpu else self.index
        )
        faiss.write_index(index_to_write, os.path.join(directory, "index.faiss"))
        meta = {
            "context": self.context.tolist() if self.context is not None else None,
            "values": self.values,
            "normalize_embeddings": self.normalize_embeddings,
            "stat": self.stat,
        }
        with open(os.path.join(directory, "meta.pkl"), "wb") as f:
            pickle.dump(meta, f)
        if self.embeddings is not None:
            np.save(os.path.join(directory, "embeddings.npy"), self.embeddings)

    @classmethod
    def load(
        cls,
        directory: str,
        embedder: BaseEmbedder,
        llm: Optional[BaseLLM] = None,
        use_gpu: bool = False,
    ) -> "FAISSDB":
        db = cls(embedder=embedder, llm=llm, use_gpu=use_gpu)
        index = faiss.read_index(os.path.join(directory, "index.faiss"))
        if use_gpu:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        db.index = index

        with open(os.path.join(directory, "meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        db.context = (
            np.array(meta["context"], dtype=object)
            if meta["context"] is not None
            else None
        )
        db.values = meta.get("values")
        db.normalize_embeddings = meta.get("normalize_embeddings", False)
        db.stat = meta.get("stat", {})

        emb_path = os.path.join(directory, "embeddings.npy")
        if os.path.exists(emb_path):
            db.embeddings = np.ascontiguousarray(np.load(emb_path), dtype=np.float32)
        return db
