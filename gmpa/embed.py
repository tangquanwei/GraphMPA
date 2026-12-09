from abc import ABC, abstractmethod
from typing import Optional, Sequence
import numpy as np
from loguru import logger


class BaseEmbedder(ABC):
    @abstractmethod
    def encode(
        self,
        text: str | Sequence[str],
        normalize_embeddings: bool = False,
        **kwargs,
    ) -> np.ndarray:
        """Encode input text(s) into a 2D float32 numpy array of shape (N, D)."""
        pass


def _ensure_2d_float32(
    embeddings: np.ndarray,
    normalize_embeddings: bool = False,
) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if normalize_embeddings:
        norms = np.linalg.norm(arr, ord=2, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = arr / norms
    return np.ascontiguousarray(arr, dtype=np.float32)


class STEmbedder(BaseEmbedder):
    """Sentence-Transformers dense embedder (e.g., BAAI/bge-m3)."""

    def __init__(
        self,
        model_name: str,
        device_map: Optional[str] = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "STEmbedder requires `sentence-transformers`. "
                "Install it with: pip install sentence-transformers"
            ) from e

        # SentenceTransformer expects None (auto-select) or a concrete device
        # such as 'cuda', 'cuda:0', 'mps', or 'cpu' — not 'auto'.
        device = None if device_map in (None, "auto") else device_map
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        logger.info(f"Loaded STEmbedder ({model_name}) on {self.model.device}")

    def encode(
        self,
        text: str | Sequence[str],
        normalize_embeddings: bool = False,
        **kwargs,
    ) -> np.ndarray:
        if isinstance(text, str):
            text = [text]
        embeddings = self.model.encode(
            list(text),
            normalize_embeddings=normalize_embeddings,
            **kwargs,
        )
        return _ensure_2d_float32(embeddings, normalize_embeddings=False)


class BgeM3Embedder(BaseEmbedder):
    """FlagEmbedding BGE-M3 dense embedder."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device_map: Optional[str] = None,
        use_fp16: bool = True,
    ):
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as e:
            raise ImportError(
                "BgeM3Embedder requires `FlagEmbedding`. "
                "Install it with: pip install FlagEmbedding"
            ) from e

        device = None if device_map in (None, "auto") else device_map
        self.model_name = model_name
        self.model = BGEM3FlagModel(model_name, use_fp16=use_fp16, device=device)
        logger.info(f"Loaded BgeM3Embedder ({model_name})")

    def encode(
        self,
        text: str | Sequence[str],
        normalize_embeddings: bool = False,
        **kwargs,
    ) -> np.ndarray:
        if isinstance(text, str):
            text = [text]
        embed = self.model.encode(list(text), **kwargs)["dense_vecs"]
        return _ensure_2d_float32(embed, normalize_embeddings=normalize_embeddings)


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI-compatible API embedder (OpenAI, vLLM, Ollama, DashScope, etc.)."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        batch_size: int = 64,
    ):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "OpenAIEmbedder requires `openai`. "
                "Install it with: pip install openai"
            ) from e

        self.model = model
        self.batch_size = batch_size
        client_kwargs = {}
        if api_key is not None:
            client_kwargs["api_key"] = api_key
        if base_url is not None:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)
        logger.info(f"Initialized OpenAIEmbedder ({model})")

    def encode(
        self,
        text: str | Sequence[str],
        normalize_embeddings: bool = False,
        **kwargs,
    ) -> np.ndarray:
        texts = [text] if isinstance(text, str) else list(text)
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            # Sort by index to guarantee ordering matches input batch
            ordered = sorted(resp.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)
        return _ensure_2d_float32(
            np.array(vectors, dtype=np.float32),
            normalize_embeddings=normalize_embeddings,
        )
