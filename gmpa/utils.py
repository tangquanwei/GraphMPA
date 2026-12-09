from typing import Any, Literal, Optional
import os
from loguru import logger


def get_device() -> str:
    """
    Detect the best available compute device (NPU -> CUDA -> MPS -> CPU).
    """
    try:
        import torch
    except ImportError:
        logger.info("PyTorch not installed; defaulting to cpu")
        return "cpu"

    try:
        import torch_npu  # noqa: F401
        from ._flash_attn_npu import patch_npu_flash_attn  # noqa: F401
    except Exception:
        pass

    device = "cpu"
    if hasattr(torch, "npu") and torch.npu.is_available():
        num_npus = torch.npu.device_count()
        logger.info(f"Available NPUs: {num_npus}")
        device = "npu:0"
    elif torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        logger.info(f"Available CUDAs: {num_gpus}")
        device = "cuda:0"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("Apple Silicon MPS is available")
        device = "mps"

    logger.info(f"Using device: {device}")
    return device


def _resolve_path_parts(
    path: str,
    name: Optional[str],
    file_type: Optional[str],
) -> tuple[str, str, str]:
    if name is None:
        directory, filename = os.path.split(path)
        stem, ext = os.path.splitext(filename)
        name = stem
        if file_type is None and ext:
            file_type = ext.lstrip(".")
        path = directory
    if file_type is None:
        raise ValueError("File type could not be inferred; pass `type` explicitly.")
    full_path = os.path.join(path, f"{name}.{file_type}") if path else f"{name}.{file_type}"
    return path, name, full_path


def save(
    obj: Any,
    path: str,
    name: Optional[str] = None,
    type: Optional[Literal["pkl", "jsonl", "faiss", "npy"]] = None,
):
    directory, _, full_path = _resolve_path_parts(path, name, type)
    if directory:
        os.makedirs(directory, exist_ok=True)
    file_type = type or os.path.splitext(full_path)[1].lstrip(".")

    match file_type:
        case "pkl":
            import pickle

            with open(full_path, "wb") as f:
                pickle.dump(obj, f)
        case "jsonl":
            import jsonlines

            with jsonlines.open(full_path, "w") as writer:
                writer.write_all(obj)
        case "faiss":
            import faiss

            faiss.write_index(obj, full_path)
        case "npy":
            import numpy as np

            np.save(full_path, obj)
        case _:
            raise ValueError(f"Unsupported file type: {file_type}")

    logger.info(f"Saved {full_path}")


def load(
    path: str,
    name: Optional[str] = None,
    type: Optional[Literal["pkl", "jsonl", "faiss", "txt", "npy"]] = None,
):
    _, _, full_path = _resolve_path_parts(path, name, type)
    file_type = type or os.path.splitext(full_path)[1].lstrip(".")

    match file_type:
        case "pkl":
            import pickle

            with open(full_path, "rb") as f:
                data = pickle.load(f)
        case "jsonl":
            import jsonlines

            with jsonlines.open(full_path) as reader:
                data = list(reader)
        case "faiss":
            import faiss

            data = faiss.read_index(full_path)
        case "txt":
            with open(full_path, "r", encoding="utf-8") as f:
                data = f.read()
        case "npy":
            import numpy as np

            data = np.load(full_path, allow_pickle=False)
        case _:
            raise ValueError(f"Unsupported file type: {file_type}")

    logger.info(f"Loaded {full_path}")
    return data


def mkdir(path: str) -> bool:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        logger.info(f"{path} created")
        return True
    return False
